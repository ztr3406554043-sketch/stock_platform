import AppKit
import Foundation

guard CommandLine.arguments.count == 6 else {
    fputs("usage: mask_desktop_icon.swift <input> <output> <inset> <size> <radius>\n", stderr)
    exit(1)
}

let inputPath = CommandLine.arguments[1]
let outputPath = CommandLine.arguments[2]
let inset = CGFloat(Double(CommandLine.arguments[3]) ?? 72)
let canvasSize = CGFloat(Double(CommandLine.arguments[4]) ?? 1024)
let radius = CGFloat(Double(CommandLine.arguments[5]) ?? 222)

let inputURL = URL(fileURLWithPath: inputPath)
let outputURL = URL(fileURLWithPath: outputPath)

guard let sourceImage = NSImage(contentsOf: inputURL) else {
    fputs("failed to load input image: \(inputPath)\n", stderr)
    exit(2)
}

let outputSize = NSSize(width: canvasSize, height: canvasSize)
guard let bitmap = NSBitmapImageRep(
    bitmapDataPlanes: nil,
    pixelsWide: Int(canvasSize),
    pixelsHigh: Int(canvasSize),
    bitsPerSample: 8,
    samplesPerPixel: 4,
    hasAlpha: true,
    isPlanar: false,
    colorSpaceName: .deviceRGB,
    bitmapFormat: [],
    bytesPerRow: 0,
    bitsPerPixel: 0
) else {
    fputs("failed to allocate bitmap\n", stderr)
    exit(3)
}

bitmap.size = outputSize

NSGraphicsContext.saveGraphicsState()
guard let context = NSGraphicsContext(bitmapImageRep: bitmap) else {
    fputs("failed to create graphics context\n", stderr)
    exit(4)
}

NSGraphicsContext.current = context

NSColor.clear.setFill()
NSBezierPath(rect: NSRect(origin: .zero, size: outputSize)).fill()

let roundedRect = NSRect(
    x: inset,
    y: inset,
    width: canvasSize - inset * 2,
    height: canvasSize - inset * 2
)
let clipPath = NSBezierPath(roundedRect: roundedRect, xRadius: radius, yRadius: radius)
clipPath.addClip()

sourceImage.draw(
    in: NSRect(origin: .zero, size: outputSize),
    from: NSRect(origin: .zero, size: sourceImage.size),
    operation: .sourceOver,
    fraction: 1
)

NSGraphicsContext.restoreGraphicsState()

guard let pngData = bitmap.representation(using: .png, properties: [:]) else {
    fputs("failed to encode png\n", stderr)
    exit(5)
}

do {
    try pngData.write(to: outputURL)
} catch {
    fputs("failed to write output: \(error.localizedDescription)\n", stderr)
    exit(6)
}
