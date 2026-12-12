"""Split abstracts into overlapping token windows without altering the original text."""


def token_offsets(tokenizer, text: str) -> list[tuple[int, int]]:
    # Character (start, end) of every token. Slicing the original string by these offsets
    # keeps casing/punctuation intact; decoding token ids would lowercase and mangle it.
    return tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]


def chunk_text(text: str, offsets: list[tuple[int, int]], size: int, overlap: float) -> list[str]:
    n = len(offsets)
    if n <= size:
        return [text]
    step = max(1, int(size * (1 - overlap)))
    chunks, start = [], 0
    while True:
        end = min(start + size, n)
        chunks.append(text[offsets[start][0]:offsets[end - 1][1]])
        if end == n:
            return chunks
        start += step
