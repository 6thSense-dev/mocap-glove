import AVKit
import OSLog
import SwiftUI
import UIKit

private let hardwareLog = Logger(subsystem: "dev.mocapglove.truedepth", category: "HardwareCapture")

@main
struct GloveDepthApp: App {
    @StateObject private var bridge = DepthBridge()

    var body: some Scene {
        WindowGroup {
            StreamView(bridge: bridge)
        }
    }
}

private struct StreamView: View {
    @ObservedObject var bridge: DepthBridge
    @Environment(\.scenePhase) private var scenePhase
    @State private var capturePending = false
    @State private var captureFeedback: String?
    @State private var volumeShortcutEnabled = false
    @State private var lastButtonEvent: String?
    @State private var previousIdleTimerSetting: Bool?

    private var canCapture: Bool { bridge.canCapture && scenePhase == .active }

    var body: some View {
        captureSurface
            .onAppear { updateIdleTimer(keepAwake: canCapture) }
            .onChange(of: canCapture) { _, ready in updateIdleTimer(keepAwake: ready) }
            .onDisappear { updateIdleTimer(keepAwake: false) }
    }

    @ViewBuilder
    private var captureSurface: some View {
        if #available(iOS 17.2, *) {
            CaptureView(content: streamView, isEnabled: canCapture, onEvent: handleCaptureEvent) { enabled in
                volumeShortcutEnabled = enabled
            }
        } else {
            streamView
        }
    }

    private func updateIdleTimer(keepAwake: Bool) {
        let app = UIApplication.shared
        if keepAwake && previousIdleTimerSetting == nil {
            previousIdleTimerSetting = app.isIdleTimerDisabled
            app.isIdleTimerDisabled = true
        } else if !keepAwake, let previousIdleTimerSetting {
            app.isIdleTimerDisabled = previousIdleTimerSetting
            self.previousIdleTimerSetting = nil
        }
    }

    private var streamView: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Glove Depth")
                        .font(.largeTitle.bold())
                        .accessibilityAddTraits(.isHeader)
                    Text("Connect your iPhone to the Mac with a USB cable. Start the stream here, then open the preview on the Mac.")
                        .foregroundStyle(.secondary)
                }
                VStack(alignment: .leading, spacing: 14) {
                    Label(bridge.status, systemImage: bridge.isEnabled ? "cable.connector" : "camera")
                        .font(.headline)
                        .accessibilityAddTraits(.updatesFrequently)
                    if bridge.isEnabled {
                        captureButton
                        Button("Stop stream", role: .destructive) { bridge.stop() }
                            .buttonStyle(.bordered)
                    } else {
                        Button("Start stream") { bridge.start() }
                            .buttonStyle(.borderedProminent)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(20)
                .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 18))
            }
            .padding(24)
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { bridge.stop() }
        }
        .task(id: captureFeedback) {
            guard captureFeedback != nil, !capturePending else { return }
            try? await Task.sleep(for: .seconds(4))
            if !Task.isCancelled { captureFeedback = nil }
        }
    }

    private var captureButton: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button {
                captureOnMac()
            } label: {
                Label("Capture on Mac", systemImage: "camera")
                    .font(.title3.weight(.semibold))
                    .frame(maxWidth: .infinity, minHeight: 48)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(!canCapture || capturePending)

            if let captureFeedback {
                Text(captureFeedback)
                    .accessibilityAddTraits(.updatesFrequently)
            } else if !bridge.canCapture {
                Text("Open the capture page on the Mac to enable this button.")
            }
            if #available(iOS 17.2, *) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(volumeShortcutEnabled ? "Or press and release either volume button."
                                                : "Volume shortcut waits for the active camera.")
                    if let lastButtonEvent {
                        Text(lastButtonEvent).accessibilityAddTraits(.updatesFrequently)
                    }
                }
                .font(.footnote)
            }
        }
        .foregroundStyle(.secondary)
    }

    @available(iOS 17.2, *)
    private func handleCaptureEvent(_ phase: AVCaptureEventPhase) {
        switch phase {
        case .began:
            lastButtonEvent = "Button pressed. Release to capture."
        case .ended:
            lastButtonEvent = captureOnMac() ? "Button released." : "Button released while capture was unavailable."
        case .cancelled:
            lastButtonEvent = "Button press cancelled."
        @unknown default:
            break
        }
    }

    @discardableResult
    private func captureOnMac() -> Bool {
        guard canCapture, !capturePending else { return false }
        capturePending = true
        captureFeedback = "Sending capture request…"
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        bridge.requestCapture { queued in
            capturePending = false
            captureFeedback = queued ? "Request queued. Check the Mac for the countdown."
                                     : "Mac preview unavailable. Reconnect and try again."
        }
        return true
    }
}

@available(iOS 17.2, *)
private struct CaptureView<Content: View>: UIViewControllerRepresentable {
    let content: Content
    let isEnabled: Bool
    let onEvent: (AVCaptureEventPhase) -> Void
    let onEnabledChange: (Bool) -> Void

    func makeUIViewController(context: Context) -> CaptureHostingController<Content> {
        CaptureHostingController(rootView: content)
    }

    func updateUIViewController(_ controller: CaptureHostingController<Content>, context: Context) {
        controller.rootView = content
        controller.onEvent = onEvent
        controller.onEnabledChange = onEnabledChange
        controller.updateAvailability(isEnabled)
    }

    static func dismantleUIViewController(_ controller: CaptureHostingController<Content>, coordinator: ()) {
        controller.removeCaptureInteraction()
    }
}

@available(iOS 17.2, *)
private final class CaptureHostingController<Content: View>: UIHostingController<Content> {
    var onEvent: ((AVCaptureEventPhase) -> Void)?
    var onEnabledChange: ((Bool) -> Void)?

    private var captureInteraction: AVCaptureEventInteraction?
    private var appeared = false
    private var captureAvailable = false

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        appeared = true
        if captureInteraction == nil {
            let interaction = AVCaptureEventInteraction(primary: { [weak self] event in
                self?.receive(event, button: "primary")
            }, secondary: { [weak self] event in
                self?.receive(event, button: "secondary")
            })
            interaction.isEnabled = false
            view.addInteraction(interaction)
            captureInteraction = interaction
            hardwareLog.info("Attached the capture interaction")
        }
        refreshInteraction()
    }

    override func viewWillDisappear(_ animated: Bool) {
        appeared = false
        refreshInteraction()
        super.viewWillDisappear(animated)
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        refreshInteraction()
    }

    func updateAvailability(_ available: Bool) {
        captureAvailable = available
        refreshInteraction()
    }

    func removeCaptureInteraction() {
        if let captureInteraction {
            captureInteraction.isEnabled = false
            viewIfLoaded?.removeInteraction(captureInteraction)
            self.captureInteraction = nil
        }
        onEvent = nil
        onEnabledChange = nil
    }

    private func refreshInteraction() {
        guard let interaction = captureInteraction, let view = viewIfLoaded else { return }
        let enabled = captureAvailable && appeared && view.window != nil && !view.bounds.isEmpty
        guard interaction.isEnabled != enabled else { return }
        interaction.isEnabled = enabled
        hardwareLog.info("Volume shortcut enabled = \(enabled)")
        DispatchQueue.main.async { [weak self] in
            guard let self, self.captureInteraction?.isEnabled == enabled else { return }
            self.onEnabledChange?(enabled)
        }
    }

    private func receive(_ event: AVCaptureEvent, button: String) {
        hardwareLog.info("Capture button \(button, privacy: .public), phase \(event.phase.rawValue)")
        onEvent?(event.phase)
    }
}
