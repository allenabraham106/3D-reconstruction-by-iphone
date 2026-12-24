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
        /// Where the robot was sent, and how that's going.
        struct Go: Codable, Equatable {
            var state: String
            var name: String?
            var done: Double?
            var error: String?
        }
        var state: String
        var map: String?
        var error: String?
        var go: Go?
    }
    struct Status: Codable { let job: Job, physics: Physics? }
    struct Scan: Codable, Identifiable, Equatable {
        let name: String, active: Bool, photo: Bool, can_make_photo: Bool
        let made: Double?
        let physics: Bool?, can_make_physics: Bool?      // missing from an older server
        var id: String { name }
    }
    struct Robot: Codable, Identifiable, Equatable {
        let id: String, name: String, height: Double, joints: Int, walks: Bool, builtin: Bool, version: String
    }
    struct Scans: Codable {
        let address: String, scans: [Scan], brush: Bool
        let robots: [Robot]?, robot: String?                    // missing from an older server
    }

    enum Server: Equatable { case starting, running, stopped(String) }

    @Published private(set) var server: Server = .starting
    @Published private(set) var scans: [Scan] = []
    @Published private(set) var address: String?
    @Published private(set) var job = Job(state: "idle")
    @Published private(set) var physics = Physics(state: "closed")
    @Published private(set) var hasBrush = true
    @Published private(set) var robots: [Robot] = []
    /// The one in use, here and on the phone.
    @Published private(set) var robot: Robot?
    @Published private(set) var robotModel: RobotModel?
    @Published private(set) var isAddingRobot = false
    @Published var robotMessage: String?
    /// Which file `robotModel` was read from: changes with the robot and with every turn.
    private(set) var robotKey = ""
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
            if let list = all.robots, list != robots { robots = list }
            let now = robots.first { $0.id == all.robot }
            if now != robot { robot = now }
            await loadRobot()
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

    /// "the treadmill": walks the robot there in the open physics room.
    func go(to phrase: String) async {
        message = await send("goto", ["to": phrase])
        await refresh()
    }

    private func post(_ path: String, _ scan: Scan) async {
        message = await send(path, ["map": scan.name])
        await refresh()
    }

    /// Asks the server to do something. Returns what went wrong, or nil.
    private func send(_ path: String, _ query: [String: String], timeout: TimeInterval = 60) async -> String? {
        guard var parts = URLComponents(url: url.appendingPathComponent(path), resolvingAgainstBaseURL: false) else { return "Bad address." }
        parts.queryItems = query.map { URLQueryItem(name: $0.key, value: $0.value) }
        parts.percentEncodedQuery = parts.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
        guard let target = parts.url else { return "Bad address." }
        var r = URLRequest(url: target)
        r.httpMethod = "POST"
        r.timeoutInterval = timeout
        r.setValue("1", forHTTPHeaderField: "X-Pioneer-Studio")
        struct Reply: Decodable { let ok: Bool; let reason: String? }
        do {
            let (data, _) = try await URLSession.shared.data(for: r)
            let reply = try JSONDecoder().decode(Reply.self, from: data)
            return reply.ok ? nil : reply.reason ?? "That didn't work."
        } catch { return error.localizedDescription }
    }

    // MARK: Humanoids

    /// Reads a URDF (or a folder or .zip with one) and switches to that robot.
    func addRobot(_ file: URL) async {
        guard !isAddingRobot else { return }
        isAddingRobot = true
        robotMessage = await send("robots/add", ["path": file.path], timeout: 900)
        isAddingRobot = false
        await refresh()
    }

    func useRobot(_ r: Robot) async { await change("use", r) }
    func turnRobot(_ r: Robot) async { await change("turn", r) }
    func removeRobot(_ r: Robot) async { await change("remove", r) }

    private func change(_ what: String, _ r: Robot) async {
        robotMessage = await send("robots/\(what)", ["id": r.id])
        await refresh()
    }

    private func loadRobot() async {
        guard let robot else { return }
        let key = robot.id + "/" + robot.version
        guard key != robotKey, var parts = URLComponents(url: url.appendingPathComponent("robots/model"), resolvingAgainstBaseURL: false) else { return }
        parts.queryItems = [URLQueryItem(name: "id", value: robot.id)]
        guard let target = parts.url, let (data, _) = try? await URLSession.shared.data(from: target),
              let model = RobotModel.load(data: data), self.robot == robot else { return }
        robotKey = key
        robotModel = model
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
