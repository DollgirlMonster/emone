import Testing

@testable import Emone

/// The background-warm gate (`EMONE_BACKGROUND_WARM_MIN_TOKENS`). The warm
/// itself needs a model and a drive: its effect is measured on the M1 Max.
@Suite struct BackgroundWarmGateTests {
    @Test func minimumDefaultsTo256AndParses() {
        #expect(RealForwardRunner.defaultBackgroundWarmMinTokens == 256)
        #expect(RealForwardRunner.parseBackgroundWarmMinTokens(nil) == 256)
        #expect(RealForwardRunner.parseBackgroundWarmMinTokens("") == 256)
        #expect(RealForwardRunner.parseBackgroundWarmMinTokens("many") == 256)
        #expect(RealForwardRunner.parseBackgroundWarmMinTokens("0") == 0)
        #expect(RealForwardRunner.parseBackgroundWarmMinTokens("-3") == 0)
        #expect(RealForwardRunner.parseBackgroundWarmMinTokens(" 512 ") == 512)
    }

    @Test func shortRequestsSkipTheWarmAndUnknownBudgetsKeepIt() {
        // No caller said how long the reply may be: behave as before.
        #expect(RealForwardRunner.backgroundWarmAllowed(tokensLeft: nil, minimum: 256))
        // The 96-token cold run that measured 11.87 against 15.95 tok/s.
        #expect(!RealForwardRunner.backgroundWarmAllowed(tokensLeft: 96, minimum: 256))
        #expect(!RealForwardRunner.backgroundWarmAllowed(tokensLeft: 255, minimum: 256))
        #expect(RealForwardRunner.backgroundWarmAllowed(tokensLeft: 256, minimum: 256))
        #expect(RealForwardRunner.backgroundWarmAllowed(tokensLeft: 2000, minimum: 256))
        // 0 turns the gate off.
        #expect(RealForwardRunner.backgroundWarmAllowed(tokensLeft: 0, minimum: 0))
    }
}
