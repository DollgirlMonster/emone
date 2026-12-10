import Foundation
import Testing

@testable import Emone
@testable import EmoneServerCore

/// A session's loaded reasoning has to equal what a request with no reasoning
/// field carries, or every request reads as a mid-session reasoning switch:
/// the prompt cache is bypassed, nothing is published, and each turn
/// prefills the whole conversation. Qwen 4 (an effort family) loaded with
/// `--thinking on` did exactly that.
@Suite("Prompt cache: loaded reasoning and the skip lines")
struct PromptCacheReasoningTests {
    /// What `ValidatedChatRequest.reasoning` holds for a request that names
    /// no reasoning (`OpenAIModels`): the profile's mode at its effective
    /// effort.
    private static func defaultRequest(
        _ profile: ServerReasoningProfile
    ) -> RequestReasoning {
        RequestReasoning(
            thinkingMode: profile.thinkingMode, effort: profile.effectiveEffort)
    }

    @Test("Thinking on with no effort loads the family default, written out")
    func effortFamilyLoadsItsDefault() {
        let loaded = RequestReasoning.loaded(
            family: .qwen38flash, thinkingMode: .on, effort: nil)
        #expect(loaded == RequestReasoning(thinkingMode: .on, effort: .xhigh))
        let profile = ServerReasoningProfile(
            family: .qwen38flash, thinkingMode: .on, reasoningEffort: nil)
        #expect(Self.defaultRequest(profile).matches(loaded))
        // The settings as given, which the session used to keep, never match
        // the default request: that was the bypass on every turn.
        let raw = RequestReasoning(thinkingMode: .on, effort: nil)
        #expect(!Self.defaultRequest(profile).matches(raw))
    }

    @Test("An explicit effort, thinking off and a binary family are kept as given")
    func otherSettingsAreUnchanged() {
        #expect(
            RequestReasoning.loaded(family: .qwen38flash, thinkingMode: .on, effort: .low)
                == RequestReasoning(thinkingMode: .on, effort: .low))
        #expect(
            RequestReasoning.loaded(family: .qwen38flash, thinkingMode: .off, effort: nil)
                == RequestReasoning(thinkingMode: .off, effort: nil))
        #expect(
            RequestReasoning.loaded(family: .qwen36, thinkingMode: .on, effort: nil)
                == RequestReasoning(thinkingMode: .on, effort: nil))
        #expect(
            RequestReasoning.loaded(family: nil, thinkingMode: .on, effort: nil)
                == RequestReasoning(thinkingMode: .on, effort: nil))
    }

    @Test("Every default request matches its own session, for every family and mode")
    func defaultRequestMatchesTheSession() {
        for family in [ModelFamily.qwen36, .qwen38flash] {
            for mode in ModelThinkingMode.allCases {
                let profile = ServerReasoningProfile(
                    family: family, thinkingMode: mode, reasoningEffort: nil)
                let loaded = RequestReasoning.loaded(
                    family: family, thinkingMode: mode, effort: nil)
                #expect(Self.defaultRequest(profile).matches(loaded))
            }
        }
    }

    @Test("The skip lines name their reason")
    func skipLines() {
        let bypass = ServerModelSession.reasoningBypassLine(
            requested: RequestReasoning(thinkingMode: .on, effort: .low),
            loaded: RequestReasoning(thinkingMode: .on, effort: .xhigh),
            promptTokens: 1_234)
        #expect(
            bypass
                == "Emone prompt_cache bypass reason=reasoning_level requested=low "
                + "loaded=xhigh prefill_tokens=1234")
        #expect(
            ServerModelSession.reasoningLevelLine(
                requested: RequestReasoning(thinkingMode: .on, effort: .medium),
                loaded: RequestReasoning(thinkingMode: .on, effort: .xhigh))
                == "Emone prompt_cache reasoning_level=medium loaded=xhigh "
                + "cached_separately=true")
        #expect(
            ServerModelSession.frontierOffLine(hasDiskTier: false, enabledByEnvironment: true)
                .hasPrefix("Emone prompt_cache frontier=off reason=no_disk_tier"))
        #expect(
            ServerModelSession.frontierOffLine(hasDiskTier: true, enabledByEnvironment: false)
                == "Emone prompt_cache frontier=off reason=EMONE_FRONTIER_CACHE")
        #expect(
            ServerModelSession.liveOnlyLine(tokens: 200_000, bytes: 5, limit: 4)
                == "Emone prompt_cache snapshot_skipped reason=over_cap tokens=200000 "
                + "state_bytes=5 limit_bytes=4 kept=live_only")
        #expect(
            frontierCaptureSkippedLine(
                position: 8_192,
                error: InferenceStateSnapshotError.exceedsLimit(bytes: 9, limit: 8))
                == "Emone prompt_cache frontier_skipped reason=over_cap tokens=8192 "
                + "state_bytes=9 limit_bytes=8\n")
    }
}
