import AppKit
import Foundation

/// Runs the robot link (`python -m robot_link.server`) and keeps up with what it's doing.
@MainActor
final class Studio: ObservableObject {
    struct Step: Codable, Identifiable, Equatable { let id: String, title: String, state: String, done: Double }
    struct Job: Codable, Equatable {
        var state: String
        var name: String?
        var started: Double?
        var finished: Double?
        var error: String?
        var steps: [Step]?
    }
    /// The MuJoCo window.
    struct Physics: Codable, Equatable {
        var state: String
        var map: String?
        var error: String?
    }
    struct Status: Codable { let job: Job, physics: Physics? }
    struct Scan: Codable, Identifiable, Equatable {
        let name: String, active: Bool, photo: Bool, can_make_photo: Bool
        let made: Double?
        let physics: Bool?, can_make_physics: Bool?      // missing from an older server
        var id: String { name }
    }
    struct Scans: Codable { let address: String, scans: [Scan], brush: Bool }

    enum Server: Equatable { case starting, running, stopped(String) }

    @Published private(set) var server: Server = .starting
    @Published private(set) var scans: [Scan] = []
    @Published private(set) var address: String?
    @Published private(set) var job = Job(state: "idle")
    @Published private(set) var physics = Physics(state: "closed")
    @Published private(set) var hasBrush = true
    @Published var message: String?

    private let url: URL
    private var process: Process?
    private var output: [String] = []

    init(url: URL = URL(string: "http://127.0.0.1:8770")!) { self.url = url }

    /// The checkout this app was built from.
    static var repo: URL? {
        let set = Bundle.main.object(forInfoDictionaryKey: "PioneerRepo") as? String
        let guess = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        return [set.map { URL(fileURLWithPath: $0) }, guess, guess.deletingLastPathComponent()].compactMap { $0 }
            .first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("robot_link/server.py").path) }
    }

    /// Starts the server, unless one is already running (say, from Terminal), then follows it.
    func run() async {
        if await !refresh() { launch() }
        while !Task.isCancelled {
            _ = await refresh()
            try? await Task.sleep(for: .seconds(1))
        }
    }

    func launch() {
        guard process?.isRunning != true else { return }
        guard let repo = Self.repo else {
            server = .stopped("The project folder has moved. Run mac/build.sh again.")
            return
        }
        let python = repo.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            server = .stopped("No Python environment at \(python.path). See the README's setup steps.")
            return
        }
        output = []
        let p = Process()
        p.executableURL = python
        p.arguments = ["-u", "-m", "robot_link.server", "--maps", "out"]
        p.currentDirectoryURL = repo
        var env = ProcessInfo.processInfo.environment    // Homebrew's tools aren't on a windowed app's PATH
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + (env["PATH"] ?? "/usr/bin:/bin")
        p.environment = env
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            if data.isEmpty { h.readabilityHandler = nil; return }
            let lines = String(decoding: data, as: UTF8.self).split(whereSeparator: \.isNewline).map(String.init)
            Task { @MainActor in
                guard let self else { return }
                self.output = Array((self.output + lines).suffix(200))
            }
        }
        p.terminationHandler = { [weak self] p in
            let code = p.terminationStatus
            Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(300))     // the last lines of output
                guard let self else { return }
                self.process = nil
                self.server = .stopped(self.output.last { !$0.contains("HTTP/1.1") } ?? "It stopped (code \(code)).")
            }
        }
        do {
            try p.run()
            process = p
            server = .starting
        } catch {
            server = .stopped(error.localizedDescription)
        }
    }

    /// Only a server this app started.
    func quit() { process?.terminate() }

    @discardableResult
    func refresh() async -> Bool {
        do {
            async let s: Scans = get("scans")
            async let st: Status = get("status")
            let (all, status) = try await (s, st)
            if scans != all.scans { scans = all.scans }
            if job != status.job { job = status.job }
            if let p = status.physics, p != physics { physics = p }
            address = all.address
            hasBrush = all.brush
            server = .running
            return true
        } catch {
            if process == nil, case .running = server { server = .stopped("Lost the connection to the server.") }
            return false
        }
    }

    private func get<T: Decodable>(_ path: String) async throws -> T {
        var r = URLRequest(url: url.appendingPathComponent(path))
        r.timeoutInterval = 5
        return try JSONDecoder().decode(T.self, from: try await URLSession.shared.data(for: r).0)
    }

    var isWorking: Bool { !["idle", "done", "failed"].contains(job.state) }

    func makePhoto(_ scan: Scan) async { await post("photo", scan) }

    /// Opens the scan's MuJoCo room, making it first if there is none.
    func openPhysics(_ scan: Scan) async { await post("physics", scan) }

    private func post(_ path: String, _ scan: Scan) async {
        var parts = URLComponents(url: url.appendingPathComponent(path), resolvingAgainstBaseURL: false)!
        parts.queryItems = [URLQueryItem(name: "map", value: scan.name)]
        var r = URLRequest(url: parts.url!)
        r.httpMethod = "POST"
        struct Reply: Decodable { let ok: Bool; let reason: String? }
        do {
            let reply = try JSONDecoder().decode(Reply.self, from: try await URLSession.shared.data(for: r).0)
            message = reply.ok ? nil : reply.reason
        } catch { message = error.localizedDescription }
        await refresh()
    }

    @Published private(set) var isAdding = false

    /// Takes a scan's .zip straight from this Mac, the same way the phone sends one.
    func add(_ file: URL) async {
        guard !isAdding else { return }
        isAdding = true
        defer { isAdding = false }
        let kept = file.deletingPathExtension().lastPathComponent.map { c in
            c.isASCII && (c.isLetter || c.isNumber || "-_.".contains(c)) ? String(c) : "_"
        }.joined()
        let stem = kept.isEmpty ? "scan" : kept
        var name = stem, n = 2
        while scans.contains(where: { $0.name == name }) { name = "\(stem)-\(n)"; n += 1 }     // never over an existing map
        var r = URLRequest(url: url.appendingPathComponent("upload"))
        r.httpMethod = "POST"
        r.timeoutInterval = 900
        r.setValue("application/zip", forHTTPHeaderField: "Content-Type")
        r.setValue(name, forHTTPHeaderField: "X-Capture-Name")
        do {
            let (_, reply) = try await URLSession.shared.upload(for: r, fromFile: file)
            message = (reply as? HTTPURLResponse)?.statusCode == 200 ? nil : "The server didn't take \(file.lastPathComponent)."
        } catch { message = error.localizedDescription }
        await refresh()
    }

    func showInFinder(_ scan: Scan) {
        guard let repo = Self.repo else { return }
        NSWorkspace.shared.activateFileViewerSelecting([repo.appendingPathComponent("out/\(scan.name)")])
    }
}
