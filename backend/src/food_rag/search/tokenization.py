"""Thai word segmentation and optional character features."""

import unicodedata

from pythainlp.tokenize import word_tokenize


def lexical_tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return [t for t in word_tokenize(text, engine="newmm", keep_whitespace=False)
            if any(char.isalnum() for char in t)]

def character_ngrams(tokens, n=3):
    """Create within-token character n-grams for Thai spelling/segmentation variants."""
    return [token[start:start + n] for token in tokens if len(token) >= n
            for start in range(len(token) - n + 1)]

# Common words in recipe requests can retrieve almost every document by themselves.
REQUEST_WORDS = frozenset(unicodedata.normalize("NFKC",
    "มี อยาก อยากได้ อยากทำ ขอ ช่วย แนะนำ หา สูตร เมนู อาหาร ทำ ทำอะไร อะไร กิน ทาน ดี "
    "ได้ ได้บ้าง บ้าง ไหม มั้ย ยังไง อย่างไร กับ และ หรือ แบบ ที่ ที่มี ใช้ ใส่ เป็น ของ "
    "ผม ฉัน ครับ ค่ะ หน่อย วันนี้ ลอง ให้ แล้ว จะ ก็ มาก มา กัน สัก ๆ ใน จาก วัตถุดิบ เท่าไหร่"
).split())


def query_terms(text):
    """Keep distinct content terms in their original order."""
    return [token for token in dict.fromkeys(lexical_tokens(text))
            if token not in REQUEST_WORDS]
