from mrag.chunking import Chunk
from mrag.llm import ExtractiveGenerator
from mrag.pipeline import build_prompt, detect_language
from mrag.store import Hit


def test_language_detection():
    assert detect_language("Quanti giorni di ferie posso prendere?") == "it"
    assert detect_language("How many vacation days do I get?") == "en"


def test_prompt_numbers_sources_and_sets_answer_language():
    hits = [Hit(Chunk("en_x#0", "en_x", "Travel", "en", "Limit is 140 euros."), 0.9)]
    prompt = build_prompt("Qual è il limite per l'hotel?", hits)
    assert "[1] (Travel, en) Limit is 140 euros." in prompt
    assert "Answer in Italian" in prompt
    assert "say you don't know" in prompt


def test_answer_has_citation_and_timings(pipeline):
    ans = pipeline.ask("What is the daily meal allowance abroad?")
    assert "60" in ans.answer and "[" in ans.answer
    assert ans.citations[0]["doc_id"] == "en_travel_expenses"
    assert set(ans.timings_ms) == {"embed", "retrieve", "generate", "total"}


def test_extractive_says_unknown_when_nothing_matches():
    ctx = [Chunk("d#0", "d", "T", "en", "Completely unrelated sentence about weather.")]
    assert ExtractiveGenerator().generate("", "budget for payroll software licences?", ctx).startswith("I don't know")


class RecordingGenerator:
    name = "recording"

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, question, context):
        self.prompts.append(prompt)
        return "ok [1]"


def test_generator_receives_grounded_prompt(pipeline):
    rec = RecordingGenerator()
    pipeline.generator = rec
    pipeline.ask("Which days are team office days?")
    assert "Tuesday and Thursday" in rec.prompts[0]
