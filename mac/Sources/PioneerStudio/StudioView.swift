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
            Rectangle().fill(Look.line).frame(width: 1)
            if picture { work } else { ScrollView { work } }
        }
        .foregroundStyle(Look.ink)
        .background(Look.paper)
        .tint(Look.accent)
    }

    private var work: some View {
        VStack(alignment: .leading, spacing: 16) {
            header
            if case .stopped(let why) = studio.server {
                Card {
                    Text("The server isn't running").font(.headline)
                    Text(why).font(.callout).foregroundStyle(Look.ink2).textSelection(.enabled)
                    Button("Start it again") { studio.launch() }.buttonStyle(StudioButton(solid: true))
                }
            }
            if let steps = studio.job.steps, studio.isWorking || studio.job.error != nil { progress(steps) }
            if !studio.isWorking, studio.job.error == nil, let done { finished(done) }
            if studio.scans.isEmpty, !studio.isWorking { firstSteps } else { scans }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 28)
        .padding(.top, 40)
        .padding(.bottom, 28)
        .frame(maxWidth: 760, alignment: .topLeading)
        .frame(maxWidth: .infinity)
        .fileImporter(isPresented: $choosing, allowedContentTypes: [.zip]) { result in
            if case .success(let file) = result { Task { await studio.add(file) } }
        }
    }

    /// What to do before there is anything to list.
    private var firstSteps: some View {
        Card(spacing: 18) {
            Text("Get started").font(.system(size: 17, weight: .semibold))
            step(1, "Pick your humanoid", "Use Pioneer, or add your own robot's URDF on the left. Your phone shows the same one.")
            step(2, "Connect your phone", "Open Pioneer Home and enter the address above in the Robot tab.")
            step(3, "Scan a room", "Walk around it with your phone, then tap Send scan. This Mac builds the map and the photo view.")
            addScan
            if let m = studio.message { Text(m).font(.callout).foregroundStyle(Look.bad) }
        }
    }

    private func step(_ n: Int, _ title: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Text("\(n)").font(.callout.weight(.semibold)).frame(width: 26, height: 26)
                .background(Look.soft, in: Circle())
            VStack(alignment: .leading, spacing: 3) {
                Text(title).fontWeight(.medium)
                Text(text).font(.callout).foregroundStyle(Look.ink2).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var addScan: some View {
        Button(studio.isAdding ? "Adding…" : "Add a scan…") { choosing = true }
            .buttonStyle(StudioButton())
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
        Card(spacing: 10) {
            HStack(spacing: 8) {
                Circle().fill(studio.server == .running ? Look.good : .orange).frame(width: 8, height: 8)
                Text(studio.server == .running ? "Ready for your phone" : studio.server == .starting ? "Starting…" : "Stopped")
                    .font(.callout).foregroundStyle(Look.ink2)
            }
            if let address = studio.address, studio.server == .running {
                HStack(spacing: 12) {
                    Text(address).font(.system(size: 25, weight: .semibold)).monospacedDigit().lineLimit(1)
                        .minimumScaleFactor(0.6).textSelection(.enabled)
                    Spacer(minLength: 0)
                    Button(copied ? "Copied" : "Copy") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(address, forType: .string)
                        copied = true
                        Task { try? await Task.sleep(for: .seconds(1.5)); copied = false }
                    }
                    .buttonStyle(StudioButton())
                }
                Text("Enter this in Pioneer Home, in the Robot tab, on the same Wi-Fi.")
                    .font(.callout).foregroundStyle(Look.ink2)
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
                Image(systemName: "checkmark.circle.fill").foregroundStyle(Look.good).font(.title2)
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(studio.job.name.map(Self.title) ?? "Your scan") is ready").font(.headline)
                    Text("It took \(time).").font(.callout).foregroundStyle(Look.ink2)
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
                            .monospacedDigit().foregroundStyle(Look.ink2)
                    }
                }
            }
            ForEach(steps.filter { $0.state != "skipped" }) { StepRow(step: $0) }
            if let error = studio.job.error {
                Text(error).font(.callout).foregroundStyle(Look.bad).textSelection(.enabled)
                if studio.job.state == "done" {
                    Text("The map itself is ready to use.").font(.callout).foregroundStyle(Look.ink2)
                }
            }
        }
    }

    private var scans: some View {
        Card(spacing: 10) {
            HStack {
                Text("Your scans").font(.system(size: 17, weight: .semibold))
                Spacer()
                addScan
            }
            if studio.scans.isEmpty { note("Your first one is on its way.") }
            ForEach(studio.scans) { row($0) }
            if !studio.hasBrush {
                note("Photo views need Brush. Download it from github.com/ArthurBrussee/brush/releases and leave it in Downloads.")
            }
            if studio.physics.state == "open" {
                note("In the physics window: W A S D or the arrow keys walk \(studio.robot?.name ?? "Pioneer"), drag turns the view, scroll zooms, Backspace starts over.")
            }
            if let m = studio.physics.error { Text(m).font(.callout).foregroundStyle(Look.bad).textSelection(.enabled) }
            if let m = studio.message { Text(m).font(.callout).foregroundStyle(Look.bad) }
        }
    }

    private func note(_ text: String) -> some View {
        Text(text).font(.callout).foregroundStyle(Look.ink2).fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder
    private func row(_ scan: Studio.Scan) -> some View {
        Rectangle().fill(Look.line).frame(height: 1)
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(Self.title(scan.name)).font(.system(size: 14, weight: .medium)).lineLimit(1).help(scan.name)
                    if scan.active {
                        Text("On your phone").font(.system(size: 11, weight: .medium)).foregroundStyle(Look.accent)
                            .padding(.horizontal, 8).padding(.vertical, 2)
                            .background(Look.accent.opacity(0.13), in: Capsule()).fixedSize()
                    }
                }
                Text(detail(scan)).font(.callout).foregroundStyle(Look.ink2)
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
        .buttonStyle(StudioButton())
        .padding(.vertical, 4)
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
        return parts.joined(separator: " · ")
    }
}

/// A tick when it's done; only the step that's running gets a bar.
private struct StepRow: View {
    let step: Studio.Step

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Image(systemName: icon).font(.system(size: 14)).foregroundStyle(tint).frame(width: 18)
                Text(step.title).foregroundStyle(step.state == "waiting" ? Look.ink2 : Look.ink)
                    .fontWeight(step.state == "running" ? .medium : .regular)
                Spacer()
                Text(label).monospacedDigit().foregroundStyle(step.state == "failed" ? Look.bad : Look.ink2)
            }
            if step.state == "running" {
                GeometryReader { g in
                    ZStack(alignment: .leading) {
                        Capsule().fill(Look.soft)
                        Capsule().fill(Look.accent).frame(width: g.size.width * min(1, max(0, step.done)))
                    }
                }
                .frame(height: 6)
                .padding(.leading, 28)
                .animation(.easeOut(duration: 0.4), value: step.done)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var icon: String {
        switch step.state {
        case "done": return "checkmark.circle.fill"
        case "failed": return "exclamationmark.circle.fill"
        case "running": return "circle.dotted"
        default: return "circle"
        }
    }

    private var tint: Color {
        switch step.state {
        case "done": return Look.good
        case "failed": return Look.bad
        case "running": return Look.accent
        default: return Look.line
        }
    }

    private var label: String {
        switch step.state {
        case "done": return ""
        case "failed": return "Failed"
        case "running": return step.done > 0 ? "\(Int(step.done * 100))%" : "Working…"
        default: return ""
        }
    }
}
