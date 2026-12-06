from rag5g.evidence import checked_answer
from rag5g.generate import Answer, REFUSAL
from rag5g.llm import Completion
from rag5g.retrieval import Hit, RetrievalResult


def sample(text, question="What does the controller do?", passage="",
           citations=(), invalid=(), refused=False):
    hit = Hit({"spec": "TS 23.501", "section": "1.2", "text": "Header\n\n" + passage}, 1, 1.0)
    return Answer(question, text, refused, list(citations), list(invalid),
                  RetrievalResult(question, [hit], None, {}), Completion(text, "test"))


def test_refuses_unsubstantiated_text_and_invalid_citations():
    assert checked_answer(sample("[citation needed]")).text == REFUSAL
    assert checked_answer(sample("Unsupported", invalid=[("TS 24.501", "5")])).refused
    assert checked_answer(sample("No evidence", refused=True)).text == REFUSAL


def test_keeps_valid_reference():
    raw = sample("Description [TS 23.501 §1.2]", citations=[("TS 23.501", "1.2")])
    assert checked_answer(raw) is raw


def test_extracts_only_retrieved_text_and_preserves_original():
    passage = "The controller handles the distribution of requests among the available nodes."
    raw = sample(passage + " Unverified claim.", passage=passage)
    safe = checked_answer(raw)
    assert safe.text == "Source excerpt [TS 23.501 §1.2]\n" + passage
    assert safe.citations == [("TS 23.501", "1.2")]
    assert not raw.citations and "Unverified" in raw.text
    assert checked_answer(sample(passage, "How does billing work?", passage)).refused


def test_exact_cause_number_and_protocol():
    passage = "Cause #71 - Example\nThis 5GMM cause indicates a test.\nCause #710 - Other\nDetails"
    ans = checked_answer(sample("Example", "What does cause #71 mean in 5GMM?", passage))
    assert "Example" in ans.text and "Other" not in ans.text
    assert checked_answer(sample("Example", "What does cause #7 mean in 5GMM?", passage)).refused
    assert checked_answer(sample("Example", "What does cause #71 mean in 5GSM?", passage)).refused
