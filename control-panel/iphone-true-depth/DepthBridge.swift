import AVFoundation
import Combine
import CoreImage
import Foundation
import ImageIO
import Network

final class DepthBridge: NSObject, ObservableObject, AVCaptureDataOutputSynchronizerDelegate {
    @Published private(set) var status = "Stream stopped."
    @Published private(set) var isEnabled = false
    @Published private(set) var canCapture = false

    private let queue = DispatchQueue(label: "dev.mocapglove.truedepth")
    private let imageContext = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    private let encoder = JSONEncoder()
    private let port = NWEndpoint.Port(integerLiteral: 38811)

    private var enabled = false
    private var generation = 0
    private var listener: NWListener?
    private var connection: NWConnection?
    private var idleTimer: DispatchSourceTimer?
    private var awaitingFrame = false
    private var streamReady = false
    private var lastRequest: TimeInterval = 0
    private var lastFrame: TimeInterval = 0
    private var sequence: UInt64 = 0
    private let shutterOrigin = UUID().uuidString
    private var shutterSequence: Int64 = 0
    private var lastShutterTime: TimeInterval?

    private var session: AVCaptureSession?
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private var videoOutput: AVCaptureVideoDataOutput?
    private var depthOutput: AVCaptureDepthDataOutput?

    func start() {
        queue.async { [weak self] in self?.arm() }
    }

    func stop() {
        queue.async { [weak self] in self?.shutDown("Stream stopped.") }
    }

    func requestCapture(completion: @escaping (Bool) -> Void) {
        let pressedAt = ProcessInfo.processInfo.systemUptime
        queue.async { [weak self] in
            let queued = self?.queueCapture(at: pressedAt) ?? false
            DispatchQueue.main.async { completion(queued) }
        }
    }

    private func queueCapture(at pressedAt: TimeInterval) -> Bool {
        guard enabled, streamReady, connection != nil, session?.isRunning == true,
              shutterSequence < Int64.max else { return false }
        shutterSequence += 1
        lastShutterTime = pressedAt
        return true
    }

    private func show(_ message: String) {
        let isEnabled = enabled
        let canCapture = streamReady
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            if self.status != message { self.status = message }
            if self.isEnabled != isEnabled { self.isEnabled = isEnabled }
            if self.canCapture != canCapture { self.canCapture = canCapture }
        }
    }

    private func arm() {
        guard !enabled else { return }
        enabled = true
        generation += 1
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startListener()
        case .notDetermined:
            show("Waiting for camera access.")
            let currentGeneration = generation
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                self?.queue.async { [weak self] in
                    guard let self = self, self.enabled, self.generation == currentGeneration else { return }
                    if granted {
                        self.startListener()
                    } else {
                        self.shutDown("Allow camera access for Glove Depth in Settings.")
                    }
                }
            }
        default:
            shutDown("Allow camera access for Glove Depth in Settings.")
        }
    }

    private func startListener() {
        do {
            let parameters = NWParameters.tcp
            parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: port)
            let socket = try NWListener(using: parameters)
            listener = socket
            socket.stateUpdateHandler = { [weak self, weak socket] state in
                guard let self = self, let socket = socket, self.listener === socket else { return }
                switch state {
                case .ready:
                    self.show("Waiting for the Mac preview.")
                case .failed:
                    self.shutDown("Could not open the local USB stream. Tap Start stream to retry.")
                default:
                    break
                }
            }
            socket.newConnectionHandler = { [weak self, weak socket] client in
                guard let self = self, let socket = socket, self.listener === socket else {
                    client.cancel()
                    return
                }
                self.accept(client)
            }
            show("Opening the USB stream.")
            socket.start(queue: queue)

            let timer = DispatchSource.makeTimerSource(queue: queue)
            idleTimer = timer
            timer.schedule(deadline: .now() + 1, repeating: 1)
            timer.setEventHandler { [weak self] in
                guard let self = self, self.connection != nil else { return }
                if ProcessInfo.processInfo.systemUptime - self.lastRequest > 5 {
                    self.dropConnection()
                    self.show("Waiting for the Mac preview.")
                }
            }
            timer.resume()
        } catch {
            shutDown("Could not open the local USB stream. Tap Start stream to retry.")
        }
    }

    private func accept(_ client: NWConnection) {
        guard connection == nil else {
            client.cancel()
            return
        }
        connection = client
        lastRequest = ProcessInfo.processInfo.systemUptime
        client.stateUpdateHandler = { [weak self, weak client] state in
            guard let self = self, let client = client, self.connection === client else { return }
            switch state {
            case .failed, .cancelled:
                self.dropConnection()
                self.show("Waiting for the Mac preview.")
            default:
                break
            }
        }
        client.start(queue: queue)
        readRequest(client)
    }

    private func readRequest(_ client: NWConnection) {
        client.receive(minimumIncompleteLength: 1, maximumLength: 1) { [weak self, weak client] data, _, _, error in
            guard let self = self, let client = client, self.connection === client else { return }
            guard error == nil, data == Data([0x46]) else {
                self.dropConnection()
                self.show("Waiting for the Mac preview.")
                return
            }
            self.lastRequest = ProcessInfo.processInfo.systemUptime
            self.awaitingFrame = true
            if self.session == nil {
                do {
                    self.show("Starting the front depth camera.")
                    try self.startCapture()
                } catch {
                    self.dropConnection()
                    self.show(error.localizedDescription)
                }
            }
        }
    }

    private func shutDown(_ message: String) {
        enabled = false
        idleTimer?.cancel()
        idleTimer = nil
        let socket = listener
        listener = nil
        socket?.cancel()
        dropConnection()
        show(message)
    }

    private func dropConnection() {
        let client = connection
        connection = nil
        awaitingFrame = false
        streamReady = false
        lastShutterTime = nil
        client?.cancel()
        synchronizer?.setDelegate(nil, queue: nil)
        synchronizer = nil
        session?.stopRunning()
        session = nil
        videoOutput = nil
        depthOutput = nil
    }

    private struct CaptureError: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    private struct FormatPair {
        let video: AVCaptureDevice.Format
        let depth: AVCaptureDevice.Format

        var rank: (Int64, Int64, Bool) {
            let videoSize = CMVideoFormatDescriptionGetDimensions(video.formatDescription)
            let depthSize = CMVideoFormatDescriptionGetDimensions(depth.formatDescription)
            return (Int64(depthSize.width) * Int64(depthSize.height),
                    Int64(videoSize.width) * Int64(videoSize.height),
                    CMFormatDescriptionGetMediaSubType(depth.formatDescription) == kCVPixelFormatType_DepthFloat32)
        }
    }

    private func captureFormat(for camera: AVCaptureDevice) -> FormatPair? {
        let pairs = camera.formats.flatMap { video -> [FormatPair] in
            let size = CMVideoFormatDescriptionGetDimensions(video.formatDescription)
            guard (480...1920).contains(size.width), (360...1440).contains(size.height) else { return [] }
            return video.supportedDepthDataFormats.compactMap { depth in
                let format = depth.formatDescription
                let encoding = CMFormatDescriptionGetMediaSubType(format)
                let depthSize = CMVideoFormatDescriptionGetDimensions(format)
                guard encoding == kCVPixelFormatType_DepthFloat32 || encoding == kCVPixelFormatType_DepthFloat16,
                      depthSize.width > 0, depthSize.height > 0,
                      abs(Double(size.width) / Double(size.height) - Double(depthSize.width) / Double(depthSize.height)) < 0.02 else {
                    return nil
                }
                return FormatPair(video: video, depth: depth)
            }
        }
        return pairs.max { first, second in
            let (firstDepth, firstVideo, firstNative) = first.rank
            let (secondDepth, secondVideo, secondNative) = second.rank
            if firstDepth != secondDepth { return firstDepth < secondDepth }
            if firstVideo != secondVideo { return firstVideo < secondVideo }
            return !firstNative && secondNative
        }
    }

    private func startCapture() throws {
        guard let camera = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front) else {
            throw CaptureError(message: "This iPhone has no front TrueDepth camera.")
        }
        guard let format = captureFormat(for: camera) else {
            throw CaptureError(message: "The front camera did not offer matching video and metric depth.")
        }
        let capture = AVCaptureSession()
        let video = AVCaptureVideoDataOutput()
        let depth = AVCaptureDepthDataOutput()
        let input = try AVCaptureDeviceInput(device: camera)
        video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        video.alwaysDiscardsLateVideoFrames = true
        depth.alwaysDiscardsLateDepthData = true
        depth.isFilteringEnabled = false

        capture.beginConfiguration()
        do {
            guard capture.canAddInput(input) else {
                throw CaptureError(message: "Could not open the front depth camera.")
            }
            capture.addInput(input)
            capture.sessionPreset = .inputPriority
            try camera.lockForConfiguration()
            camera.activeFormat = format.video
            camera.activeDepthDataFormat = format.depth
            camera.unlockForConfiguration()
            guard capture.canAddOutput(video) else {
                throw CaptureError(message: "Could not configure front camera video.")
            }
            capture.addOutput(video)
            guard capture.canAddOutput(depth) else {
                throw CaptureError(message: "Could not configure front camera depth.")
            }
            capture.addOutput(depth)

            guard let videoLink = video.connection(with: .video), let depthLink = depth.connection(with: .depthData) else {
                throw CaptureError(message: "Could not connect synchronized video and depth.")
            }
            for link in [videoLink, depthLink] where link.isVideoMirroringSupported {
                link.automaticallyAdjustsVideoMirroring = false
                link.isVideoMirrored = false
            }
            // Leave both outputs in the same native sensor orientation.
            depthLink.isEnabled = true
        } catch {
            capture.commitConfiguration()
            throw error
        }
        capture.commitConfiguration()

        let paired = AVCaptureDataOutputSynchronizer(dataOutputs: [video, depth])
        paired.setDelegate(self, queue: queue)
        session = capture
        videoOutput = video
        depthOutput = depth
        synchronizer = paired
        capture.startRunning()
        if !capture.isRunning {
            throw CaptureError(message: "Could not start the front depth camera. Close other camera apps and retry.")
        }
    }

    func dataOutputSynchronizer(
        _ synchronizer: AVCaptureDataOutputSynchronizer,
        didOutput synchronizedDataCollection: AVCaptureSynchronizedDataCollection
    ) {
        let now = ProcessInfo.processInfo.systemUptime
        guard self.synchronizer === synchronizer, let client = connection, awaitingFrame, now - lastFrame >= 0.095,
              let video = videoOutput, let depth = depthOutput,
              let image = synchronizedDataCollection.synchronizedData(for: video) as? AVCaptureSynchronizedSampleBufferData,
              let distance = synchronizedDataCollection.synchronizedData(for: depth) as? AVCaptureSynchronizedDepthData,
              !image.sampleBufferWasDropped, !distance.depthDataWasDropped,
              let rgb = CMSampleBufferGetImageBuffer(image.sampleBuffer) else { return }

        let depthData = distance.depthData
        guard depthData.depthDataAccuracy == .absolute else {
            show("The phone sent relative depth. Waiting for measured distances.")
            return
        }
        guard let calibration = depthData.cameraCalibrationData else {
            show("Waiting for the iPhone camera calibration.")
            return
        }
        let depthBuffer = depthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32).depthDataMap
        guard let packet = makePacket(rgb: rgb, depth: depthBuffer, calibration: calibration) else {
            show("Waiting for matching video, depth, and camera calibration.")
            return
        }

        sequence += 1
        lastFrame = now
        awaitingFrame = false
        client.send(content: packet, completion: .contentProcessed { [weak self, weak client] error in
            guard let self = self, let client = client, self.connection === client else { return }
            if error == nil {
                self.streamReady = true
                self.show("Streaming video and depth to the Mac.")
                self.readRequest(client)
            } else {
                self.dropConnection()
                self.show("Waiting for the Mac preview.")
            }
        })
    }

    private func makePacket(rgb: CVPixelBuffer, depth: CVPixelBuffer, calibration: AVCameraCalibrationData) -> Data? {
        let width = CVPixelBufferGetWidth(rgb)
        let height = CVPixelBufferGetHeight(rgb)
        let depthWidth = CVPixelBufferGetWidth(depth)
        let depthHeight = CVPixelBufferGetHeight(depth)
        let reference = calibration.intrinsicMatrixReferenceDimensions
        guard width > 0, height > 0, depthWidth > 0, depthHeight > 0,
              abs(Double(width) / Double(height) - Double(depthWidth) / Double(depthHeight)) < 0.02,
              reference.width > 0, reference.height > 0,
              abs(Double(width) / Double(height) - Double(reference.width / reference.height)) < 0.02 else {
            return nil
        }
        let matrix = calibration.intrinsicMatrix
        let scaleX = Double(width) / Double(reference.width)
        let scaleY = Double(height) / Double(reference.height)
        let intrinsics = [Double(matrix.columns.0.x) * scaleX, Double(matrix.columns.1.y) * scaleY,
                          Double(matrix.columns.2.x) * scaleX, Double(matrix.columns.2.y) * scaleY]
        guard intrinsics.allSatisfy(\.isFinite), intrinsics[0] > 0, intrinsics[1] > 0,
              intrinsics[2] >= 0, intrinsics[2] < Double(width),
              intrinsics[3] >= 0, intrinsics[3] < Double(height) else { return nil }

        let compression = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        guard let jpeg = imageContext.jpegRepresentation(of: CIImage(cvPixelBuffer: rgb),
                                                          colorSpace: colorSpace,
                                                          options: [compression: 0.82]),
              let linearDepth = depthBytes(depth, width: depthWidth, height: depthHeight) else { return nil }
        let now = ProcessInfo.processInfo.systemUptime
        let shutterAge = lastShutterTime.map { Int(min(1_000_000, max(0, (now - $0) * 1_000))) }
        let header = FrameHeader(
            sequence: sequence + 1,
            shutter_origin: shutterOrigin,
            shutter_sequence: shutterSequence,
            shutter_age_ms: shutterAge,
            rgb_bytes: jpeg.count,
            depth_bytes: linearDepth.count,
            width: width,
            height: height,
            depth_width: depthWidth,
            depth_height: depthHeight,
            intrinsics: intrinsics,
            lens_correction: lensCorrection(calibration)
        )
        guard let json = try? encoder.encode(header) else { return nil }
        var jsonLength = UInt32(json.count).bigEndian
        var packet = Data(capacity: 4 + json.count + jpeg.count + linearDepth.count)
        withUnsafeBytes(of: &jsonLength) { packet.append(contentsOf: $0) }
        packet.append(json)
        packet.append(jpeg)
        packet.append(linearDepth)
        return packet
    }

    private func depthBytes(_ image: CVPixelBuffer, width: Int, height: Int) -> Data? {
        guard CVPixelBufferGetPixelFormatType(image) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferLockBaseAddress(image, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        let rowSize = width * MemoryLayout<Float32>.size
        let stride = CVPixelBufferGetBytesPerRow(image)
        guard let base = CVPixelBufferGetBaseAddress(image), stride >= rowSize else { return nil }
        let bytes = base.assumingMemoryBound(to: UInt8.self)
        // iPhone Float32 memory is little-endian. Strip any pixel-buffer row padding.
        var data = Data(capacity: rowSize * height)
        for row in 0..<height {
            data.append(bytes.advanced(by: row * stride), count: rowSize)
        }
        return data
    }

    private func lensCorrection(_ calibration: AVCameraCalibrationData) -> LensCorrection? {
        let reference = calibration.intrinsicMatrixReferenceDimensions
        let center = calibration.lensDistortionCenter
        let stride = MemoryLayout<Float>.size
        guard let data = calibration.lensDistortionLookupTable, data.count % stride == 0,
              data.count / stride >= 2, data.count <= 1024 * stride,
              center.x.isFinite, center.y.isFinite else { return nil }
        var table = [Float](repeating: 0, count: data.count / stride)
        _ = table.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        guard table.allSatisfy(\.isFinite) else { return nil }
        return LensCorrection(reference_width: Double(reference.width),
                              reference_height: Double(reference.height),
                              center: [Double(center.x), Double(center.y)],
                              table: table)
    }

    private struct LensCorrection: Encodable {
        let reference_width: Double
        let reference_height: Double
        let center: [Double]
        let table: [Float]
    }

    private struct FrameHeader: Encodable {
        let version = 1
        let sequence: UInt64
        let shutter_origin: String
        let shutter_sequence: Int64?
        let shutter_age_ms: Int?
        let rgb_bytes: Int
        let depth_bytes: Int
        let width: Int
        let height: Int
        let depth_width: Int
        let depth_height: Int
        let intrinsics: [Double]
        let lens_correction: LensCorrection?
    }
}
