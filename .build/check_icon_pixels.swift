import AppKit
import Foundation

func sample(_ path: String) {
    let url = URL(fileURLWithPath: path)
    guard let image = NSImage(contentsOf: url) else {
        print("load failed", path)
        return
    }
    var rect = NSRect(origin: .zero, size: image.size)
    guard let cg = image.cgImage(forProposedRect: &rect, context: nil, hints: nil) else {
        print("cg failed", path)
        return
    }
    let width = cg.width
    let height = cg.height
    guard let data = cg.dataProvider?.data else {
        print("data failed", path)
        return
    }
    let ptr = CFDataGetBytePtr(data)!
    let bpp = 4
    func px(_ x: Int, _ y: Int) -> String {
        let yy = max(0, min(height - 1, y))
        let xx = max(0, min(width - 1, x))
        let offset = (yy * width + xx) * bpp
        let r = ptr[offset]
        let g = ptr[offset + 1]
        let b = ptr[offset + 2]
        let a = ptr[offset + 3]
        return "(\(r),\(g),\(b),\(a))"
    }
    print(path)
    for point in [(0,0),(8,8),(20,20),(40,40),(72,72),(80,80),(100,100)] {
        print("\(point):", px(point.0, point.1))
    }
}

sample("/Users/zhoutaoran/Desktop/stock_platform/desktop_app/resources/AppIcon.svg.png")
