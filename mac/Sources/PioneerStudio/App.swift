import AppKit
import SwiftUI

@main
struct PioneerStudioApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("Pioneer Studio", id: "main") {
            StudioView(studio: delegate.studio)
                .frame(minWidth: 900, idealWidth: 1000, minHeight: 640, idealHeight: 720)
        }
        .windowResizability(.contentMinSize)
        .defaultSize(width: 1000, height: 720)
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let studio = Studio()

    func applicationDidFinishLaunching(_ note: Notification) {
        // PioneerStudio --picture window.png: draws the window once and quits (for CI)
        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "--picture"), i + 1 < args.count {
            Task {
                guard await studio.refresh() else { print("no server"); exit(1) }
                let r = ImageRenderer(content: StudioView(studio: studio, picture: true).frame(width: 1000, height: 760))
                r.scale = 2
                guard let tiff = r.nsImage?.tiffRepresentation,
                      let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]) else { exit(1) }
                do { try png.write(to: URL(fileURLWithPath: args[i + 1])); exit(0) } catch { print(error); exit(1) }
            }
            return
        }
        NSApp.setActivationPolicy(.regular)
        NSApp.activate()
        Task { await studio.run() }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { !studio.isWorking }

    func applicationShouldTerminate(_ app: NSApplication) -> NSApplication.TerminateReply {
        guard studio.isWorking else { return .terminateNow }
        let a = NSAlert()
        a.messageText = "Still working on a scan"
        a.informativeText = "Quitting stops it. Photo view training starts over next time."
        a.addButton(withTitle: "Keep working")
        a.addButton(withTitle: "Quit anyway")
        return a.runModal() == .alertSecondButtonReturn ? .terminateNow : .terminateCancel
    }

    func applicationWillTerminate(_ note: Notification) { studio.quit() }
}
