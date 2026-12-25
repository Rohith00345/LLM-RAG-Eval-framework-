"""Page Object for the demo chat UI (Playwright, Python)."""

from __future__ import annotations


class ChatPage:
    def __init__(self, page, base_url: str) -> None:
        self.page = page
        self.base_url = base_url

    def open(self) -> None:
        self.page.goto(self.base_url)

    def ask(self, question: str) -> None:
        self.page.get_by_test_id("question-input").fill(question)
        self.page.get_by_test_id("send-button").click()

    def answer_text(self) -> str:
        locator = self.page.get_by_test_id("answer")
        locator.wait_for(state="visible")
        # Wait until the async /chat response has rendered.
        self.page.wait_for_function(
            "document.querySelector('[data-testid=answer]').textContent.length > 0")
        return locator.inner_text()

    def citations_text(self) -> str:
        return self.page.get_by_test_id("citations").inner_text()
