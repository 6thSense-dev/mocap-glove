import Foundation
import Vision

let joints: [(String, VNHumanHandPoseObservation.JointName)] = [
    ("wrist", .wrist),
    ("thumbCMC", .thumbCMC), ("thumbMCP", .thumbMP), ("thumbIP", .thumbIP), ("thumbTip", .thumbTip),
    ("indexMCP", .indexMCP), ("indexPIP", .indexPIP), ("indexDIP", .indexDIP), ("indexTip", .indexTip),
    ("middleMCP", .middleMCP), ("middlePIP", .middlePIP), ("middleDIP", .middleDIP), ("middleTip", .middleTip),
    ("ringMCP", .ringMCP), ("ringPIP", .ringPIP), ("ringDIP", .ringDIP), ("ringTip", .ringTip),
    ("littleMCP", .littleMCP), ("littlePIP", .littlePIP), ("littleDIP", .littleDIP), ("littleTip", .littleTip),
]

func respond(_ message: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: message) else {
        FileHandle.standardOutput.write(Data("{\"error\":\"Apple Vision returned an invalid result.\"}\n".utf8))
        return
    }
    FileHandle.standardOutput.write(data + Data([0x0a]))
}

func describe(_ observation: VNHumanHandPoseObservation) throws -> [String: Any] {
    let points = try observation.recognizedPoints(.all)
    var landmarks: [String: [Double]] = [:]
    for (name, joint) in joints {
        guard let point = points[joint] else { continue }
        let values = [Double(point.location.x), Double(point.location.y), Double(point.confidence)]
        if values.allSatisfy(\.isFinite) {
            landmarks[name] = values
        }
    }
    let chirality: String
    switch observation.chirality {
    case .left:
        chirality = "left"
    case .right:
        chirality = "right"
    case .unknown:
        chirality = "unknown"
    @unknown default:
        chirality = "unknown"
    }
    return ["landmarks": landmarks, "chirality": chirality]
}

let request = VNDetectHumanHandPoseRequest()
request.maximumHandCount = 2

while let line = readLine() {
    autoreleasepool {
        guard let image = Data(base64Encoded: line) else {
            respond(["error": "Apple Vision could not read the camera frame."])
            return
        }
        do {
            let handler = VNImageRequestHandler(data: image, orientation: .up, options: [:])
            try handler.perform([request])
            let hands = try (request.results ?? []).map(describe)
            respond(["hands": hands])
        } catch {
            respond(["error": "Apple Vision could not track this camera frame."])
        }
    }
}
