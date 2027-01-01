import AppKit
import CoreText

// Match the repository's logo.svg. Outline the glyphs so icon generation
// doesn't depend on the SVG viewer's text or gradient support.
func wordmark(_ ctx: CGContext) {
    func glyphs(_ text: String, _ weight: NSFont.Weight) -> CGPath {
        let font = NSFont.systemFont(ofSize: 80, weight: weight) as CTFont
        let line = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [.font: font]))
        let path = CGMutablePath()
        for run in CTLineGetGlyphRuns(line) as! [CTRun] {
            for index in 0..<CTRunGetGlyphCount(run) {
                var glyph: CGGlyph = 0
                var position = CGPoint.zero
                let range = CFRange(location: index, length: 1)
                CTRunGetGlyphs(run, range, &glyph)
                CTRunGetPositions(run, range, &position)
                if let outline = CTFontCreatePathForGlyph(font, glyph, nil) {
                    path.addPath(outline, transform: CGAffineTransform(translationX: position.x, y: position.y))
                }
            }
        }
        return path
    }
    let x = glyphs("x", .semibold)
    let name = glyphs("Infer", .bold)
    let a = x.boundingBoxOfPath, b = name.boundingBoxOfPath
    let gap: CGFloat = 4
    let width = a.width + gap + b.width
    let scale: CGFloat = 710 / width
    ctx.translateBy(x: 512 - width * scale / 2, y: 512 - b.midY * scale)
    ctx.scaleBy(x: scale, y: scale)
    ctx.saveGState()
    ctx.translateBy(x: -a.minX, y: 0)
    ctx.addPath(x)
    ctx.clip()
    let colors = [0x00D4AA, 0x0099CC, 0x2563EB].map { color($0).cgColor }
    let gradient = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB)!, colors: colors as CFArray, locations: nil)!
    ctx.drawLinearGradient(gradient, start: CGPoint(x: a.minX, y: a.maxY), end: CGPoint(x: a.maxX, y: a.minY), options: [])
    ctx.restoreGState()
    ctx.translateBy(x: a.width + gap - b.minX, y: 0)
    ctx.addPath(name)
    ctx.setFillColor(color(0x1E293B).cgColor)
    ctx.fillPath()
}

// Four leaves and the central node from the Agent WebUI mark. Wider
// gaps keep the silhouette clear at menu bar and small Dock sizes.
func symbol(_ ctx: CGContext, template: Bool) {
    ctx.saveGState()
    ctx.translateBy(x: 512, y: 512)
    let scale: CGFloat = template ? 16 : 11
    ctx.scaleBy(x: scale, y: -scale)
    for i in 0..<4 {
        ctx.setFillColor(color(template ? 0 : [0x0099CC, 0x2563EB, 0x0099CC, 0x00BA99][i]).cgColor)
        ctx.move(to: CGPoint(x: -3, y: -4))
        ctx.addCurve(to: CGPoint(x: -22, y: -22), control1: CGPoint(x: -14, y: -4), control2: CGPoint(x: -21, y: -11))
        ctx.addCurve(to: CGPoint(x: -3, y: -4), control1: CGPoint(x: -11, y: -22), control2: CGPoint(x: -4, y: -14))
        ctx.fillPath()
        ctx.setAlpha(template ? 0.78 : 0.65)
        ctx.move(to: CGPoint(x: -10, y: -27))
        ctx.addQuadCurve(to: CGPoint(x: 0, y: -10), control: CGPoint(x: -3, y: -20))
        ctx.addQuadCurve(to: CGPoint(x: 10, y: -27), control: CGPoint(x: 3, y: -20))
        ctx.addLine(to: CGPoint(x: 0, y: -30))
        ctx.fillPath()
        ctx.setAlpha(1)
        ctx.rotate(by: .pi / 2)
    }
    ctx.setFillColor(color(template ? 0 : 0x1E293B).cgColor)
    ctx.fillEllipse(in: CGRect(x: -4.5, y: -4.5, width: 9, height: 9))
    ctx.restoreGState()
}

func color(_ rgb: Int) -> NSColor {
    NSColor(srgbRed: CGFloat(rgb >> 16) / 255, green: CGFloat((rgb >> 8) & 255) / 255,
            blue: CGFloat(rgb & 255) / 255, alpha: 1)
}

func canvas(_ width: Int) -> NSBitmapImageRep {
    let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: width,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
    let ctx = NSGraphicsContext.current!.cgContext
    ctx.scaleBy(x: CGFloat(width)/1024, y: CGFloat(width)/1024)
    return bitmap
}

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let n = size * scale
        let bitmap = canvas(n)
        let ctx = NSGraphicsContext.current!.cgContext
        let tile = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 184, yRadius: 184)
        NSGradient(starting: color(0xFFFFFF), ending: color(0xE2F1FA))!.draw(in: tile, angle: -65)
        tile.lineWidth = 8
        color(0xC9DCE9).setStroke()
        tile.stroke()
        if size <= 32 { symbol(ctx, template: false) } else { wordmark(ctx) }
        let suffix = scale == 1 ? "" : "@2x"
        try bitmap.representation(using: .png, properties: [:])!.write(to:
            folder.appendingPathComponent("icon_\(size)x\(size)\(suffix).png"))
    }
}

let menu = canvas(40)
symbol(NSGraphicsContext.current!.cgContext, template: true)
try menu.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
