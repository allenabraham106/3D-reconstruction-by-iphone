import Foundation
import UIKit

/// Keeps the screen awake and asks iOS for background time while a long zip/upload runs,
/// so auto-lock or a trip to the Home screen doesn't kill it halfway.
@MainActor
func withBackgroundTime<T>(_ name: String, _ body: () async throws -> T) async rethrows -> T {
    let id = UIApplication.shared.beginBackgroundTask(withName: name)
    let wasIdle = UIApplication.shared.isIdleTimerDisabled
    UIApplication.shared.isIdleTimerDisabled = true
    defer {
        UIApplication.shared.isIdleTimerDisabled = wasIdle
        UIApplication.shared.endBackgroundTask(id)
    }
    return try await body()
}

struct CaptureItem: Identifiable, Hashable {
    var id: URL { url }
    let url: URL
    let name: String
    let date: Date
    let frameCount: Int
    let sizeBytes: Int64
    let hasDepth: Bool
    let hasMesh: Bool
    let isComplete: Bool   // transforms.json written
    let durationSeconds: Double?
    let distanceMeters: Double?
    /// First keyframe, for the thumbnail.
    let thumbnailURL: URL?
}

/// Lists captures in Documents/Captures (also visible in the Files app under "On My iPhone → PhoneScan"),
/// zips them for sharing, and uploads them to a reconstruction server.
@MainActor
final class CaptureLibrary: ObservableObject {
    @Published private(set) var items: [CaptureItem] = []
    @Published var busyItem: URL?
    @Published var status: String?

    nonisolated static var capturesDirectory: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        var dir = docs.appendingPathComponent("Captures", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        // Multi-GB scans would fill the user's iCloud backup.
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? dir.setResourceValues(values)
        return dir
    }

    /// Listing walks every file of every capture, so it runs off the main thread.
    func refresh() {
        Task {
            items = await Task.detached(priority: .userInitiated) { Self.scan() }.value
        }
    }

    nonisolated private static func scan() -> [CaptureItem] {
        let fm = FileManager.default
        let dirs = (try? fm.contentsOfDirectory(at: Self.capturesDirectory,
                                                includingPropertiesForKeys: [.creationDateKey, .isDirectoryKey],
                                                options: [.skipsHiddenFiles])) ?? []
        return dirs.compactMap { url -> CaptureItem? in
            let values = try? url.resourceValues(forKeys: [.creationDateKey, .isDirectoryKey])
            guard values?.isDirectory == true else { return nil }
            let images = ((try? fm.contentsOfDirectory(atPath: url.appendingPathComponent("images").path)) ?? [])
                .filter { $0.hasSuffix(".jpg") }.sorted()
            let meta = (try? Data(contentsOf: url.appendingPathComponent("metadata.json")))
                .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            return CaptureItem(
                url: url,
                name: url.lastPathComponent,
                date: values?.creationDate ?? .distantPast,
                frameCount: images.count,
                sizeBytes: Self.directorySize(url),
                hasDepth: fm.fileExists(atPath: url.appendingPathComponent("depth").path),
                hasMesh: fm.fileExists(atPath: url.appendingPathComponent("mesh.ply").path),
                isComplete: fm.fileExists(atPath: url.appendingPathComponent("transforms.json").path),
                durationSeconds: meta?["duration_seconds"] as? Double,
                distanceMeters: meta?["distance_m"] as? Double,
                thumbnailURL: images.first.map { url.appendingPathComponent("images").appendingPathComponent($0) }
            )
        }
        .sorted { $0.date > $1.date }
    }

    func delete(_ item: CaptureItem) {
        try? FileManager.default.removeItem(at: item.url)
        refresh()
    }

    /// Zips a capture folder using the system's built-in archiver (NSFileCoordinator .forUploading).
    func makeZip(_ item: CaptureItem) async throws -> URL {
        busyItem = item.url
        status = "Zipping \(item.name)…"
        defer { busyItem = nil }
        let source = item.url
        do {
            let zip = try await withBackgroundTime("Zip scan") {
                try await Task.detached(priority: .userInitiated) { try Self.zipDirectory(source) }.value
            }
            status = nil
            return zip
        } catch {
            status = "Zip failed: \(error.localizedDescription)"
            throw error
        }
    }

    /// POSTs the zipped capture to `<server>/upload` (see tools/receive_server.py).
    func upload(_ item: CaptureItem, server: String) async {
        let trimmed = server.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            status = "No upload server set. Add one in Settings → Upload server (run tools/receive_server.py on your computer), or use Share to send the scan."
            return
        }
        guard let base = URL(string: trimmed), base.scheme != nil else {
            status = "Invalid server URL: \(server)"
            return
        }
        // Check the server is there before zipping and sending hundreds of MB to it.
        var probe = URLRequest(url: base)
        probe.timeoutInterval = 5
        do {
            _ = try await URLSession.shared.data(for: probe)
        } catch {
            status = "Can't reach \(trimmed). Is tools/receive_server.py running there, on the same Wi-Fi? Or use Share to send the scan."
            return
        }
        do {
            let zip = try await makeZip(item)
            busyItem = item.url
            defer { busyItem = nil; try? FileManager.default.removeItem(at: zip) }
            let size = (try? FileManager.default.attributesOfItem(atPath: zip.path)[.size] as? Int64) ?? 0
            status = "Uploading \(ByteCountFormatter.string(fromByteCount: size, countStyle: .file))…"

            var request = URLRequest(url: base.appendingPathComponent("upload"))
            request.httpMethod = "POST"
            request.timeoutInterval = 900
            request.setValue("application/zip", forHTTPHeaderField: "Content-Type")
            request.setValue(item.name, forHTTPHeaderField: "X-Capture-Name")

            let (data, response) = try await withBackgroundTime("Upload scan") {
                try await URLSession.shared.upload(for: request, fromFile: zip)
            }
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            let body = String(data: data, encoding: .utf8) ?? ""
            status = code == 200 ? "Uploaded \(item.name) ✓" : "Server returned \(code): \(body.prefix(200))"
        } catch {
            status = "Upload failed: \(error.localizedDescription)"
        }
    }

    nonisolated private static func zipDirectory(_ dir: URL) throws -> URL {
        let dest = FileManager.default.temporaryDirectory.appendingPathComponent(dir.lastPathComponent + ".zip")
        try? FileManager.default.removeItem(at: dest)

        var coordinatorError: NSError?
        var copyError: Error?
        NSFileCoordinator().coordinate(readingItemAt: dir, options: [.forUploading], error: &coordinatorError) { zipped in
            do { try FileManager.default.copyItem(at: zipped, to: dest) } catch { copyError = error }
        }
        if let coordinatorError { throw coordinatorError }
        if let copyError { throw copyError }
        return dest
    }

    nonisolated private static func directorySize(_ url: URL) -> Int64 {
        guard let e = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.totalFileAllocatedSizeKey]) else {
            return 0
        }
        var total: Int64 = 0
        for case let file as URL in e {
            total += Int64((try? file.resourceValues(forKeys: [.totalFileAllocatedSizeKey]).totalFileAllocatedSize) ?? 0)
        }
        return total
    }
}
