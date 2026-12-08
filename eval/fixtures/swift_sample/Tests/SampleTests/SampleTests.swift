import Sample
import XCTest

final class SampleTests: XCTestCase {
    func testGreeting() {
        XCTAssertEqual(greeting("Ada"), "Hello, Ada")
    }
}
