import Foundation
import NIOCore
import NIOHTTP1

extension ServerHTTPHandler {
    /// `POST /v1/x/score` (`ScoreRequest`): exact log-probabilities of fixed
    /// candidates after raw text. It queues behind generations on the model's
    /// lane like any request, because it runs the same runner. A backend
    /// that cannot score answers 501.
    func handleScore(body: ByteBuffer, context: ChannelHandlerContext) {
        let decoded: ScoreRequest
        do {
            decoded = try JSONDecoder().decode(
                ScoreRequest.self, from: Data(body.readableBytesView)
            ).validated()
        } catch let error as ServerRequestError {
            writeRequestError(
                context, error, status: HTTPResponseStatus(statusCode: error.httpStatus),
                surface: .chat)
            return
        } catch {
            writeRequestError(
                context,
                .invalid(
                    message: "malformed score request: expected model, prompt and candidates",
                    param: nil, code: "invalid_json"),
                status: .badRequest, surface: .chat)
            return
        }
        let request: ScoreRequest
        let scoring: any ContinuationScoring
        do {
            let target = try servedModel(named: decoded.model)
            // Without a router `servedModel` answers for any name, so the
            // single model's id is checked here, as chat validation does.
            guard router != nil || decoded.model == target.id else {
                throw ServerRequestError.unknownModel
            }
            guard let backendScoring = backend as? any ContinuationScoring else {
                throw ServerRequestError.unsupportedOperation("score")
            }
            scoring = backendScoring
            request = ScoreRequest(
                model: target.id, prompt: decoded.prompt, candidates: decoded.candidates)
        } catch let error as ServerRequestError {
            writeRequestError(
                context, error, status: HTTPResponseStatus(statusCode: error.httpStatus),
                surface: .chat)
            return
        } catch {
            writeRequestError(
                context, .invalid(message: "\(error)", param: nil, code: "server_error"),
                status: .internalServerError, surface: .chat)
            return
        }
        let contextBox = SendableContext(context)
        activeTask = childChannels.startTask {
            do {
                let result = try await self.lane(for: decoded.model).run {
                    try await scoring.score(request)
                }
                self.writeJSON(
                    contextBox.value, status: .ok, object: result.jsonObject(), surface: .chat)
            } catch let error as ServerRequestError {
                self.writeRequestError(
                    contextBox.value, error,
                    status: HTTPResponseStatus(statusCode: error.httpStatus), surface: .chat)
            } catch is CancellationError {
                return
            } catch {
                self.writeRequestError(
                    contextBox.value,
                    .invalid(message: "scoring failed: \(error)", param: nil, code: "server_error"),
                    status: .internalServerError, surface: .chat)
            }
        }
    }
}
