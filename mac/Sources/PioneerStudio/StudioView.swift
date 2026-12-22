import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct StudioView: View {
    @ObservedObject var studio: Studio
    /// Drawn once into an image, where scrolling and live 3D views don't show.
    var picture = false
    @State private var copied = false
    @State private var choosing = false

    var body: some View {
        HStack(spacing: 0) {
            RobotPanel(studio: studio, picture: picture).frame(width: 380)
            Divider()
            if picture { work } else { ScrollView { work } }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var work: some View {
        VStack(alignment: .leading, spacing: 22) {
            header
            if case .stopped(let why) = studio.server {
                Card {
                    Text("The server isn't running").font(.headline)
                    Text(why).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                    Button("Start it again") { studio.launch() }
                }
            }
            if let steps = studio.job.steps, studio.isWorking || studio.job.error != nil { progress(steps) }
            if !studio.isWorking, studio.job.error == nil, let done { finished(done) }
            if studio.scans.isEmpty, !studio.isWorking { firstSteps } else { scans }
            Spacer(minLength: 0)
        }
        .padding(28)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .fileImporter(isPresented: $choosing, allowedContentTypes: [.zip]) { result in
            if case .success(let file) = result { Task { await studio.add(file) } }
        }
    }

    /// What to do before there is anything to list.
    private var firstSteps: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("Get started").font(.title3.weight(.semibold))
            step(1, "Pick your humanoid", "Use Pioneer, or add your own robot's URDF on the left. Your phone shows the same one.")
            step(2, "Connect your phone", "Open Pioneer Home and enter the address above in the Robot tab.")
            step(3, "Scan a room", "Walk around it with your phone, then tap Send scan. This Mac builds the map and the photo view.")
            addScan
            if let m = studio.message { Text(m).font(.callout).foregroundStyle(.red) }
        }
    }

    private func step(_ n: Int, _ title: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Text("\(n)").font(.callout.weight(.semibold)).frame(width: 26, height: 26)
                .background(Color.accentColor.opacity(0.18), in: Circle())
            VStack(alignment: .leading, spacing: 3) {
                Text(title).fontWeight(.medium)
                Text(text).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var addScan: some View {
        Button(studio.isAdding ? "Adding…" : "Add a scan…") { choosing = true }
            .help("A scan's .zip, saved or AirDropped from Pioneer Home")
            .disabled(studio.isAdding || studio.isWorking || studio.server != .running)
    }

    /// Scans are named by the moment they were made: "2026-12-22_09-11-03" reads better as a date.
    static func title(_ name: String) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        guard name.count == 19, let t = f.date(from: name) else { return name }
        return "Scan from " + t.formatted(date: .abbreviated, time: .shortened)
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Circle().fill(studio.server == .running ? .green : .orange).frame(width: 9, height: 9)
                Text(studio.server == .running ? "Ready for your phone" : studio.server == .starting ? "Starting…" : "Stopped")
                    .foregroundStyle(.secondary)
            }
            if let address = studio.address, studio.server == .running {
                HStack(spacing: 12) {
                    Text(address).font(.system(size: 24, weight: .semibold, design: .rounded)).textSelection(.enabled)
                    Button(copied ? "Copied" : "Copy") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(address, forType: .string)
                        copied = true
                        Task { try? await Task.sleep(for: .seconds(1.5)); copied = false }
                    }
                }
                Text("In Pioneer Home, enter this address in the Robot tab. Your phone has to be on the same Wi-Fi.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    /// How long the last job took, in words.
    private var done: String? {
        guard studio.job.state == "done", let a = studio.job.started, let b = studio.job.finished else { return nil }
        return Duration.seconds(max(1, b - a)).formatted(.units(allowed: [.hours, .minutes, .seconds], width: .wide, maximumUnitCount: 2))
    }

    private func finished(_ time: String) -> some View {
        Card {
            HStack(spacing: 10) {
                Image(systemName: "checkmark.circle.fill").foregroundStyle(.green).font(.title2)
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(studio.job.name.map(Self.title) ?? "Your scan") is ready").font(.headline)
                    Text("It took \(time).").font(.callout).foregroundStyle(.secondary)
                }
            }
        }
    }

    private func progress(_ steps: [Studio.Step]) -> some View {
        Card {
            HStack {
                Text(studio.job.name.map(Self.title) ?? "Scan").font(.headline)
                Spacer()
                if studio.isWorking, let t = studio.job.started {
                    TimelineView(.periodic(from: .now, by: 1)) { now in
                        Text(Duration.seconds(max(0, now.date.timeIntervalSince1970 - t)).formatted(.time(pattern: .hourMinuteSecond)))
                            .monospacedDigit().foregroundStyle(.secondary)
                    }
                }
            }
            ForEach(steps.filter { $0.state != "skipped" }) { StepRow(step: $0) }
            if let error = studio.job.error {
                Text(error).font(.callout).foregroundStyle(.red).textSelection(.enabled)
                if studio.job.state == "done" {
                    Text("The map itself is ready to use.").font(.callout).foregroundStyle(.secondary)
                }
            }
        }
    }

    private var scans: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Your scans").font(.title3.weight(.semibold))
                Spacer()
                addScan
            }
            if studio.scans.isEmpty {
                Text("Your first one is on its way.").foregroundStyle(.secondary)
            }
            ForEach(studio.scans) { row($0) }
            if !studio.hasBrush {
                Text("Photo views need Brush. Download it from github.com/ArthurBrussee/brush/releases and leave it in Downloads.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            if studio.physics.state == "open" {
                Text("In the physics window: arrow keys walk \(studio.robot?.name ?? "Pioneer"), drag turns the view, scroll zooms, Backspace starts over.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            if let m = studio.physics.error { Text(m).font(.callout).foregroundStyle(.red).textSelection(.enabled) }
            if let m = studio.message { Text(m).font(.callout).foregroundStyle(.red) }
        }
    }

    @ViewBuilder
    private func row(_ scan: Studio.Scan) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(Self.title(scan.name)).fontWeight(.medium).help(scan.name)
                Text(detail(scan)).font(.callout).foregroundStyle(.secondary)
            }
            Spacer()
            if !scan.photo, scan.can_make_photo {
                Button("Make photo view") { Task { await studio.makePhoto(scan) } }
                    .disabled(studio.isWorking || !studio.hasBrush)
            }
            if scan.physics == true || scan.can_make_physics == true { physicsButton(scan) }
            Button { studio.showInFinder(scan) } label: { Image(systemName: "folder") }
                .help("Show in Finder")
        }
        .padding(.vertical, 6)
        Divider()
    }

    private func physicsButton(_ scan: Studio.Scan) -> some View {
        let made = scan.physics == true, now = studio.physics
        let opening = now.state == "opening" && now.map == scan.name
        return Button(opening ? "Opening…" : "Physics") { Task { await studio.openPhysics(scan) } }
            .help(made ? "Walk your humanoid around this room and push the furniture"
                  : "Turns this scan into a MuJoCo room with furniture that moves")
            .disabled(now.state != "closed" || (!made && studio.isWorking))
    }

    private func detail(_ s: Studio.Scan) -> String {
        var parts = [s.photo ? "Map and photo view" : "Map"]
        if let t = s.made { parts.append(Date(timeIntervalSince1970: t).formatted(date: .abbreviated, time: .omitted)) }
        if s.physics == true { parts.append("physics") }
        if s.active { parts.append("in use") }
        return parts.joined(separator: " · ")
    }
}

private struct StepRow: View {
    let step: Studio.Step

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(step.title).foregroundStyle(step.state == "waiting" ? .secondary : .primary)
                Spacer()
                Text(label).monospacedDigit().foregroundStyle(step.state == "failed" ? .red : .secondary)
            }
            .font(.callout)
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.primary.opacity(0.1))
                    Capsule().fill(step.state == "failed" ? .red : step.state == "done" ? .green : .accentColor)
                        .frame(width: g.size.width * min(1, max(0, step.done)))
                }
            }
            .frame(height: 5)
            .animation(.easeOut(duration: 0.4), value: step.done)
        }
        .accessibilityElement(children: .combine)
    }

    private var label: String {
        switch step.state {
        case "done": return "Done"
        case "failed": return "Failed"
        case "running": return step.done > 0 ? "\(Int(step.done * 100))%" : "Working…"
        default: return ""
        }
    }
}

private struct Card<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 12) { content }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.045), in: RoundedRectangle(cornerRadius: 14))
    }
}
