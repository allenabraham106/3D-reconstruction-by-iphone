import AppKit
import SwiftUI

/// Pioneer Home's look on the Mac: plain surfaces, the robot as the hero, one blue accent.
/// The colours are the phone's (ios/PhoneScan/Theme.swift).
enum Look {
    static let paper = tone(0xF5F5F6, 0x0D0E10)
    static let card = tone(0xFFFFFF, 0x18191C)
    static let ink = tone(0x16181D, 0xF2F2F3)
    static let ink2 = tone(0x5F6268, 0xA0A2A7)
    static let line = tone(0xE6E6E8, 0x2A2B2F)
    static let soft = tone(0xECECEE, 0x222327)
    static let accent = tone(0x3E6AE1, 0x5B82F0)
    static let good = tone(0x2FA45A, 0x3DBE6C)
    static let bad = tone(0xC93A2E, 0xF0695E)
    /// The studio behind the robot: lit in the middle, falling off to the edges.
    static let glow = tone(0xFFFFFF, 0x34373E)
    static let wall = tone(0xDFE1E5, 0x141518)

    private static func tone(_ light: UInt32, _ dark: UInt32) -> Color {
        Color(nsColor: NSColor(name: nil) { a in
            let v = a.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? dark : light
            return NSColor(srgbRed: CGFloat((v >> 16) & 0xFF) / 255, green: CGFloat((v >> 8) & 0xFF) / 255,
                           blue: CGFloat(v & 0xFF) / 255, alpha: 1)
        })
    }
}

/// One solid button per place, quiet ones for the rest.
struct StudioButton: ButtonStyle {
    var solid = false
    var wide = false
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: wide ? 14 : 12.5, weight: .medium))
            .foregroundStyle(solid ? Look.card : Look.ink)
            .padding(.horizontal, wide ? 16 : 12)
            .frame(maxWidth: wide ? .infinity : nil)
            .frame(height: wide ? 42 : 29)
            .background(solid ? Look.ink : Look.soft, in: Capsule())
            .contentShape(Capsule())
            .opacity(!enabled ? 0.4 : configuration.isPressed ? 0.7 : 1)
    }
}

struct Card<Content: View>: View {
    var spacing: CGFloat = 12
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: spacing) { content }
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Look.card, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(Look.line, lineWidth: 1))
    }
}
