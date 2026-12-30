"""The one prompt used everywhere: baseline, training, serving and evaluation."""

SYSTEM_PROMPT = "أنت محرر أخبار محترف. تلخص الأخبار العربية بدقة وإيجاز دون إضافة معلومات غير موجودة في النص."
USER_TEMPLATE = (
    "لخص الخبر التالي في جملة واحدة قصيرة (حوالي 25 كلمة) باللغة العربية الفصحى. "
    "اكتب الملخص فقط دون أي مقدمة.\n\nالخبر:\n{article}"
)


def build_messages(article: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(article=article.strip())},
    ]
