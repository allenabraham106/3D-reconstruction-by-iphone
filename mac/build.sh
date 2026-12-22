#!/bin/bash
# Builds "Pioneer Studio.app" next to this script. Needs Xcode; run it again after a git pull.
set -euo pipefail
cd "$(dirname "$0")"
swift build -c release
app="Pioneer Studio.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$(swift build -c release --show-bin-path)/PioneerStudio" "$app/Contents/MacOS/"
icons="$(mktemp -d)/icon.iconset"; mkdir "$icons"
art=$(ls -S ../ios/PhoneScan/Assets.xcassets/AppIcon.appiconset/*.png | head -1)
for s in 16 32 128 256 512; do
  sips -z $s $s "$art" --out "$icons/icon_${s}x${s}.png" > /dev/null
  sips -z $((s * 2)) $((s * 2)) "$art" --out "$icons/icon_${s}x${s}@2x.png" > /dev/null
done
iconutil -c icns "$icons" -o "$app/Contents/Resources/icon.icns"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>com.allenabraham.PioneerStudio</string>
  <key>CFBundleName</key><string>Pioneer Studio</string>
  <key>CFBundleExecutable</key><string>PioneerStudio</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>NSLocalNetworkUsageDescription</key><string>Your phone sends its scans to this Mac.</string>
  <key>PioneerRepo</key><string>$(cd .. && pwd | sed 's/&/\&amp;/g; s/</\&lt;/g')</string>
</dict></plist>
PLIST
codesign --force --sign - "$app"
echo "Built $(pwd)/$app"
