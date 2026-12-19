"""Deterministic mock LLM client for unit tests and offline evaluation."""

import json
import re

from chatwithtender.llm.base import LLMClient

_EXCERPT_RE = re.compile(r"\[Page\s+(\d+)\s*\|[^\]]*\]\s*(.+)")


def _parse_context_lines(user_prompt: str) -> list[tuple[int, str]]:
    matches: list[tuple[int, str]] = []
    for line in user_prompt.splitlines():
        m = _EXCERPT_RE.match(line.strip())
        if m:
            matches.append((int(m.group(1)), m.group(2).strip()))
    return matches


def _extract_question(user_prompt: str) -> str:
    m = re.search(r"Question:\s*(.+)$", user_prompt, re.DOTALL)
    return m.group(1).strip() if m else user_prompt


class MockLLMClient(LLMClient):
    """Deterministic rule-based mock LLM that grounds answers in retrieved excerpts."""

    def __init__(self, force_response: str | None = None) -> None:
        self.force_response = force_response

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Return deterministic grounded JSON or rewritten query based on prompt type."""
        if self.force_response is not None:
            return self.force_response

        sys_lower = system_prompt.lower()
        if "rewrite the follow-up" in sys_lower:
            q = _extract_question(user_prompt)
            return q.replace("it", "the tender").strip()

        if "extract basic tender metadata" in sys_lower:
            return self._mock_basic(user_prompt)
        if "extract key tender dates" in sys_lower:
            return self._mock_dates(user_prompt)
        if "extract financial terms" in sys_lower:
            return self._mock_financial(user_prompt)
        if "extract eligibility criteria" in sys_lower:
            return self._mock_eligibility(user_prompt)
        if "extract scope, technical specs" in sys_lower:
            return self._mock_scope_commercial(user_prompt)
        if "bid preparation checklist" in sys_lower:
            return self._mock_checklist(user_prompt)
        if "bidder risk flags" in sys_lower:
            return self._mock_risks(user_prompt)
        if "grading a rag answer" in sys_lower:
            return json.dumps({"correct": True, "reason": "Mock judge pass"})

        return self._mock_qa(user_prompt)

    def _mock_qa(self, user_prompt: str) -> str:
        excerpts = _parse_context_lines(user_prompt)
        question = _extract_question(user_prompt).lower()
        q_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", question)
            if len(tok) > 2
            and tok not in {"what", "the", "is", "are", "for", "this", "any", "how", "when"}
        }

        best_page = None
        best_text = ""
        best_overlap = 0
        for page, text in excerpts:
            t_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
            overlap = len(q_tokens & t_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_page = page
                best_text = text

        if best_page is None or best_overlap == 0:
            return json.dumps(
                {
                    "answer": "Not found in this document.",
                    "citations": [],
                    "confidence": "low",
                    "found": False,
                }
            )

        quote = " ".join(best_text.split()[:20])
        return json.dumps(
            {
                "answer": best_text,
                "citations": [{"page": best_page, "quote": quote}],
                "confidence": "high" if best_overlap >= 2 else "medium",
                "found": True,
            }
        )

    def _find_match(
        self, excerpts: list[tuple[int, str]], pattern: str
    ) -> tuple[str | None, int | None, str | None]:
        rx = re.compile(pattern, re.IGNORECASE)
        for page, text in excerpts:
            m = rx.search(text)
            if m:
                val = m.group(1).strip() if m.groups() else m.group(0).strip()
                quote = " ".join(text.split()[:18])
                return val, page, quote
        return None, None, None

    def _field(self, val: object, page: int | None, quote: str | None) -> dict[str, object]:
        return {"value": val, "page": page, "evidence_quote": quote}

    def _mock_basic(self, user_prompt: str) -> str:
        excerpts = _parse_context_lines(user_prompt)
        fields = {
            "tender_number": self._field(
                *self._find_match(
                    excerpts, r"(?:Bid Number|Tender (?:Reference|ID|No|Ref)):\s*([^\n]+)"
                )
            ),
            "title": self._field(*self._find_match(excerpts, r"Title:\s*([^\n]+)")),
            "issuing_organisation": self._field(
                *self._find_match(excerpts, r"Issuing Organisation:\s*([^\n]+)")
            ),
            "department": self._field(*self._find_match(excerpts, r"Department:\s*([^\n]+)")),
            "location": self._field(*self._find_match(excerpts, r"Location:\s*([^\n]+)")),
            "submission_mode": self._field(
                *self._find_match(excerpts, r"Submission Mode:\s*([^\n]+)")
            ),
            "portal": self._field(*self._find_match(excerpts, r"(?:via|Portal)\s+([^\n(]+)")),
            "contact_details": self._field(
                *self._find_match(excerpts, r"Contact Details:\s*([^\n]+)")
            ),
        }
        return json.dumps(fields)

    def _mock_dates(self, user_prompt: str) -> str:
        excerpts = _parse_context_lines(user_prompt)
        fields = {
            "published_date": self._field(
                *self._find_match(excerpts, r"Published Date:\s*([^\n]+)")
            ),
            "bid_submission_deadline": self._field(
                *self._find_match(excerpts, r"Bid Submission Deadline:\s*([^\n]+)")
            ),
            "bid_opening_date": self._field(
                *self._find_match(excerpts, r"Bid Opening Date:\s*([^\n]+)")
            ),
            "pre_bid_meeting_date": self._field(
                *self._find_match(excerpts, r"Pre-Bid Meeting Date:\s*([^\n]+)")
            ),
            "bid_validity_days": self._field(
                *self._find_match(excerpts, r"Bid Validity:\s*(\d+\s*days)")
            ),
        }
        return json.dumps(fields)

    def _mock_financial(self, user_prompt: str) -> str:
        excerpts = _parse_context_lines(user_prompt)
        msme_val, msme_p, msme_q = self._find_match(
            excerpts, r"(exempted from (?:paying )?EMD|No EMD exemption)"
        )
        fields = {
            "estimated_value": self._field(
                *self._find_match(excerpts, r"(?:estimated[^\n]*?INR\s*[\d,]+)")
            ),
            "emd_amount": self._field(*self._find_match(excerpts, r"(?:EMD[^\n]*?INR\s*[\d,]+)")),
            "emd_exemption_for_msme": self._field(
                None if msme_val is None else ("no emd" not in msme_val.lower()),
                msme_p,
                msme_q,
            ),
            "tender_fee": self._field(
                *self._find_match(
                    excerpts,
                    r"(?:tender (?:document )?fee[^\n]*?INR\s*[\d,]+"
                    r"|Processing fee of INR\s*[\d,]+)",
                )
            ),
            "performance_security": self._field(
                *self._find_match(excerpts, r"(\d+%\s*of\s*(?:the\s*)?contract value)")
            ),
        }
        return json.dumps(fields)

    def _mock_eligibility(self, user_prompt: str) -> str:
        excerpts = _parse_context_lines(user_prompt)
        elig = []
        docs = []
        for page, text in excerpts:
            if "turnover" in text.lower():
                elig.append(
                    {
                        "category": "Turnover",
                        "requirement": text[:160],
                        "page": page,
                        "evidence_quote": " ".join(text.split()[:15]),
                    }
                )
            if "experience" in text.lower():
                elig.append(
                    {
                        "category": "Experience",
                        "requirement": text[:160],
                        "page": page,
                        "evidence_quote": " ".join(text.split()[:15]),
                    }
                )
            if "documents required" in text.lower() or "upload:" in text.lower():
                docs.append(
                    {
                        "value": text[:180],
                        "page": page,
                        "evidence_quote": " ".join(text.split()[:15]),
                    }
                )
        return json.dumps({"eligibility": elig, "documents_required": docs})

    def _mock_scope_commercial(self, user_prompt: str) -> str:
        excerpts = _parse_context_lines(user_prompt)
        scope = [text[:120] for _, text in excerpts if "scope" in text.lower()][:5]
        tech = [text[:120] for _, text in excerpts if "specification" in text.lower()][:5]
        return json.dumps(
            {
                "scope_of_work_summary": scope,
                "technical_specifications_key_points": tech,
                "evaluation_method": self._field(
                    *self._find_match(excerpts, r"(L1[^\n.]+|QCBS[^\n.]+)")
                ),
                "payment_terms": self._field(*self._find_match(excerpts, r"(Payment Terms[^\n]+)")),
                "delivery_or_completion_period": self._field(
                    *self._find_match(excerpts, r"(\d+\s*days\s*from[^\n.]+)")
                ),
                "penalties_and_liquidated_damages": self._field(
                    *self._find_match(excerpts, r"((?:Liquidated Damages|Penalty)[^\n]+)")
                ),
                "warranty_or_amc": self._field(
                    *self._find_match(excerpts, r"(\d+-year[^\n.]+(?:warranty|AMC|SLA)[^\n.]*)")
                ),
            }
        )

    def _mock_checklist(self, user_prompt: str) -> str:
        excerpts = _parse_context_lines(user_prompt)
        p1 = excerpts[0][0] if excerpts else 1
        return json.dumps(
            {
                "groups": [
                    {
                        "category": "Before bidding",
                        "items": [
                            {
                                "task": "Verify turnover and experience eligibility",
                                "due_date": None,
                                "page": p1,
                            }
                        ],
                    },
                    {
                        "category": "Documents to prepare",
                        "items": [
                            {
                                "task": "Prepare GST, PAN, CA turnover certificate, OEM MAF",
                                "due_date": None,
                                "page": p1,
                            }
                        ],
                    },
                    {
                        "category": "Financial",
                        "items": [
                            {
                                "task": "Arrange EMD / Udyam exemption and tender fee",
                                "due_date": None,
                                "page": p1,
                            }
                        ],
                    },
                    {
                        "category": "Technical",
                        "items": [
                            {
                                "task": "Confirm technical compliance sheet",
                                "due_date": None,
                                "page": p1,
                            }
                        ],
                    },
                    {
                        "category": "Submission",
                        "items": [
                            {
                                "task": "Submit bid online before deadline",
                                "due_date": None,
                                "page": p1,
                            }
                        ],
                    },
                ]
            }
        )

    def _mock_risks(self, user_prompt: str) -> str:
        excerpts = _parse_context_lines(user_prompt)
        flags = []
        for page, text in excerpts:
            lower = text.lower()
            if "no price variation" in lower:
                flags.append(
                    {
                        "severity": "medium",
                        "reason": "No price variation clause; bidder bears all inflation risk.",
                        "page": page,
                        "quote": "No price variation clause is applicable",
                    }
                )
            if "unilaterally" in lower:
                flags.append(
                    {
                        "severity": "high",
                        "reason": "Buyer can terminate contract unilaterally for convenience.",
                        "page": page,
                        "quote": "terminate the contract unilaterally",
                    }
                )
            if "mandatory site visit" in lower:
                flags.append(
                    {
                        "severity": "medium",
                        "reason": "Mandatory site visit required before bidding.",
                        "page": page,
                        "quote": "conduct a mandatory site visit",
                    }
                )
        return json.dumps({"flags": flags})
