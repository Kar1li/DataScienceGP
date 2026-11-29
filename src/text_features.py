#!/usr/bin/env python3
"""
Synopsis text -> dense embedding features.

The course theme is foundation models, so the natural move is a pretrained
sentence encoder. This environment could not download one (the network runs at
~50 KB/s; a transformer checkpoint plus torch is well over a gigabyte). So the
implementation here is **TF-IDF followed by truncated SVD** -- latent semantic
analysis -- which is the classical embedding method that transformer encoders
superseded.

This is a real limitation and it is stated as such in the report: LSA captures
*lexical* co-occurrence, not semantic paraphrase. Two synopses about the same
premise using different words will be far apart in LSA space and close in a
sentence-encoder space. `Encoder` is therefore written as a drop-in interface
so a transformer can be substituted without touching the rest of the pipeline.

Two implementation notes:

1. The document-term matrix is kept **sparse**. A dense 14,500 x 20,000 float32
   matrix is ~2.3 GB; the sparse form is ~30 MB.
2. Truncated SVD is computed by **randomised SVD** (Halko et al.), because
   materialising the full matrix to call `numpy.linalg.svd` is exactly what we
   are trying to avoid. The random projection is what makes it affordable.

Vocabulary and IDF weights are fitted on TRAINING documents only.
"""
from __future__ import annotations

import html
import math
import re
from collections import Counter

import numpy as np

TAG_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"[a-z][a-z'\-]{1,}")
URL_RE = re.compile(r"https?://\S+|www\.\S+")

# AniList synopses carry a surprising amount of non-story text: source
# attributions, "no synopsis yet" placeholders and physical-release notes.
# Left in, these dominate the embeddings -- the first clustering attempt
# produced "clusters" defined by the words *dvd*, *blu-ray* and *anidb*, i.e.
# provenance rather than narrative. Stripping them is a data-cleaning fix, not
# a modelling tweak.
INLINE_BOILERPLATE = [
    re.compile(r"\(\s*source\s*:[^)]*\)", re.I),
    re.compile(r"\[\s*source\s*:[^\]]*\]", re.I),
    re.compile(r"\(\s*note\s*:[^)]*\)", re.I),
    re.compile(r"\bno synopsis (?:yet|available|has been added)[^.]*\.?", re.I),
    re.compile(r"\bno (?:summary|description) (?:yet|available)[^.]*\.?", re.I),
]
LINE_BOILERPLATE = re.compile(
    r"^\s*(?:source|note|adapted from|based on)\s*[:\-]", re.I)

# Whole sentences that state provenance rather than story. These survive the
# line filter because they are embedded mid-paragraph ("Adaptation of the
# manga by ... . The story follows ..."). They are only dropped when SHORT:
# a long sentence that merely opens with "Based on a true story, ..." usually
# carries plot, and removing it would destroy real signal.
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
SENTENCE_BOILERPLATE = re.compile(
    r"^\s*(?:it is |this is )?(?:an?\s+)?adaptations?\b"
    r"|^\s*(?:based on|adapted from)\b"
    r"|^\s*(?:the\s+)?(?:manga|light novel|web novel|visual novel|novel|"
    r"video game|game)\s+(?:by|written|was|is|series)\b", re.I)
MAX_BOILERPLATE_SENTENCE_WORDS = 20

# A deliberate short list: aggressive stopword removal hurts genre detection
# ("school", "life", "world" are all informative in this corpus). The second
# group is publisher/aggregator names that leak *provenance* into the features.
STOPWORDS = {
    "the", "and", "a", "an", "of", "to", "in", "is", "it", "that", "as", "on",
    "with", "his", "her", "she", "he", "they", "their", "them", "this", "for",
    "be", "are", "was", "were", "by", "from", "at", "or", "but", "not", "who",
    "which", "when", "while", "has", "have", "had", "its", "into", "one",
    "after", "before", "then", "than", "so", "such", "also", "can", "will",
    "now", "new", "own", "other", "only", "just", "him", "out", "up", "down",
    "there", "where", "how", "what", "all", "some", "more", "most", "no",
    # provenance / release boilerplate
    "anidb", "ann", "crunchyroll", "myanimelist", "wikipedia", "mal",
    "source", "sources", "news", "network", "official", "website", "dvd",
    "blu", "ray", "bundled", "volume", "vol", "included", "specials",
    "summary", "synopsis", "note", "written", "adapted", "based",
    # medium / structure vocabulary
    #
    # The first clustering attempt returned clusters defined by *episode*,
    # *ova*, *season* and *adaptation* -- i.e. what the release IS rather than
    # what the story is about. That is a defensible thing to cluster on, but it
    # is not what RQ3 asks. Removing this vocabulary is a deliberate statement
    # of the research question: we want narrative themes, so medium terms are
    # treated as noise. The cost is that genuinely medium-related structure
    # becomes invisible to RQ3; the metadata columns still carry it for RQ1/RQ2.
    "episode", "episodes", "series", "season", "seasons", "ova", "ovas",
    "ona", "onas", "tv", "special", "short", "shorts", "movie", "movies",
    "film", "films", "anime", "manga", "adaptation", "adaptations",
    "original", "sequel", "prequel", "spin", "off", "broadcast", "aired",
    "airing", "release", "released", "premiere", "television", "animation",
    "animated", "version", "part", "parts", "th", "nd", "rd", "st",
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    "eighth", "ninth", "tenth", "story", "stories", "follows", "follow",
    "begins", "starts", "featuring", "starring", "produced", "directed",
    "created", "written", "studio",
}


def strip_boilerplate(s: str) -> str:
    """Remove source attributions, placeholders and release notes."""
    if not s:
        return ""
    # Normalise the escaped newlines AniList returns BEFORE line splitting,
    # otherwise the whole synopsis is one line and the line filter never fires.
    s = s.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    s = html.unescape(s)
    s = TAG_RE.sub(" ", s)
    keep = []
    for line in s.split("\n"):
        if LINE_BOILERPLATE.match(line):
            continue
        keep.append(line)
    s = " ".join(keep)
    for pat in INLINE_BOILERPLATE:
        s = pat.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # sentence-level provenance, only when the sentence is short
    sentences = SENTENCE_SPLIT.split(s)
    kept = [sent for sent in sentences
            if not (SENTENCE_BOILERPLATE.match(sent)
                    and len(sent.split()) <= MAX_BOILERPLATE_SENTENCE_WORDS)]
    return " ".join(kept).strip()


def clean_text(s: str) -> str:
    """Strip HTML tags/entities and non-story boilerplate."""
    if not s:
        return ""
    s = strip_boilerplate(s)
    # A short synopsis made entirely of attribution text becomes empty here,
    # which is the correct outcome: it has no story content to embed.
    return re.sub(r"\s+", " ", s).strip()


def tokenize(s: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(clean_text(s).lower())
            if t not in STOPWORDS]


class CSR:
    """Minimal compressed-sparse-row matrix (only what this project needs)."""

    def __init__(self, indptr, indices, data, shape):
        self.indptr = indptr
        self.indices = indices
        self.data = data
        self.shape = shape

    def __len__(self):
        return self.shape[0]

    @property
    def nnz(self):
        return len(self.data)

    def matmul(self, W: np.ndarray) -> np.ndarray:
        """X @ W for dense W of shape (n_features, m)."""
        n, m = self.shape[0], W.shape[1]
        out = np.zeros((n, m), dtype=np.float64)
        for i in range(n):
            s, e = self.indptr[i], self.indptr[i + 1]
            if s == e:
                continue
            out[i] = self.data[s:e] @ W[self.indices[s:e]]
        return out

    def row(self, i):
        s, e = self.indptr[i], self.indptr[i + 1]
        return self.indices[s:e], self.data[s:e]

    def lmatmul(self, Q: np.ndarray) -> np.ndarray:
        """Q.T @ X for dense Q of shape (n_samples, m) -> (m, n_features).

        Computed by accumulating sparse outer products rather than
        materialising X densely: a dense 14.5k x 20k float64 matrix is ~2.3 GB,
        which is precisely what the sparse form exists to avoid.
        """
        m = Q.shape[1]
        out = np.zeros((m, self.shape[1]), dtype=np.float64)
        for i in range(self.shape[0]):
            idx, val = self.row(i)
            if len(idx):
                out[:, idx] += np.outer(Q[i], val)
        return out

    def sq_sum(self) -> float:
        """Frobenius norm squared, without densifying."""
        return float((self.data ** 2).sum())

    def mean_axis0(self) -> np.ndarray:
        out = np.zeros(self.shape[1], dtype=np.float64)
        for i in range(self.shape[0]):
            idx, val = self.row(i)
            if len(idx):
                out[idx] += val
        return out / max(self.shape[0], 1)

    def dense(self) -> np.ndarray:
        """Only safe for small matrices -- kept for tests, not for 14k x 20k."""
        out = np.zeros(self.shape, dtype=np.float64)
        for i in range(self.shape[0]):
            idx, val = self.row(i)
            out[i, idx] = val
        return out


class SparseTFIDF:
    """TF-IDF with sublinear TF and smoothed IDF, L2-normalised per document."""

    def __init__(self, min_df=3, max_features=20000, sublinear_tf=True):
        self.min_df = min_df
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf

    def fit(self, docs: list[str]) -> "SparseTFIDF":
        df = Counter()
        for d in docs:
            df.update(set(tokenize(d)))
        # A term must appear in at least `min_df` TRAINING documents. This is a
        # train-only statistic; computing it on the whole corpus would leak.
        terms = [(t, c) for t, c in df.items() if c >= self.min_df]
        terms.sort(key=lambda tc: (-tc[1], tc[0]))
        terms = terms[:self.max_features]
        self.vocab_ = {t: i for i, (t, _) in enumerate(terms)}
        n = len(docs)
        self.idf_ = np.array([math.log((1 + n) / (1 + df[t])) + 1.0
                              for t, _ in terms])
        return self

    def transform(self, docs: list[str]) -> CSR:
        v = self.vocab_
        indptr = np.zeros(len(docs) + 1, dtype=np.int64)
        idx_all: list[int] = []
        val_all: list[float] = []
        for i, d in enumerate(docs):
            counts = Counter(t for t in tokenize(d) if t in v)
            if counts:
                js = np.fromiter((v[t] for t in counts), dtype=np.int64,
                                 count=len(counts))
                cs = np.fromiter(counts.values(), dtype=np.float64,
                                 count=len(counts))
                tf = (1.0 + np.log(cs)) if self.sublinear_tf else cs
                w = tf * self.idf_[js]
                norm = np.sqrt((w * w).sum())
                if norm > 0:
                    w = w / norm
                    order = np.argsort(js)
                    idx_all.extend(js[order].tolist())
                    val_all.extend(w[order].tolist())
            indptr[i + 1] = len(idx_all)
        return CSR(indptr, np.array(idx_all, dtype=np.int64),
                   np.array(val_all, dtype=np.float64),
                   (len(docs), len(v)))

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)


class RandomizedSVD:
    """Truncated SVD of a sparse matrix via random projection.

    Halko, Martinsson & Tropp (2011), "Finding structure with randomness".
    `n_oversamples` extra dimensions and `n_iter` power iterations improve
    accuracy on matrices with slowly decaying spectra, which TF-IDF matrices
    have.
    """

    def __init__(self, n_components=64, n_oversamples=10, n_iter=4, seed=0):
        self.n_components = n_components
        self.n_oversamples = n_oversamples
        self.n_iter = n_iter
        self.seed = seed

    def fit(self, X: CSR) -> "RandomizedSVD":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        k = min(self.n_components, min(n, d) - 1)
        p = k + self.n_oversamples
        Omega = rng.normal(size=(d, p))
        Y = X.matmul(Omega)                   # (n, p)
        Q, _ = np.linalg.qr(Y)                # (n, p)
        # Power iterations sharpen the range estimate. The dimensions matter:
        # X is (n, d) and Q is (n, p), so X.T @ Q is (d, p). Writing X @ Q here
        # is dimensionally wrong yet does NOT always raise -- when d < n the
        # row indices stay in range and numpy silently returns nonsense, which
        # is how a broken SVD produces plausible-looking embeddings.
        for _ in range(self.n_iter):
            Z = X.lmatmul(Q).T                # (d, p) == X.T @ Q
            Qz, _ = np.linalg.qr(Z)           # (d, p)
            Y = X.matmul(Qz)                  # (n, p)
            Q, _ = np.linalg.qr(Y)            # (n, p)
        B = X.lmatmul(Q)                      # (p, d) == Q.T @ X
        U, S, Vt = np.linalg.svd(B, full_matrices=False)
        self.components_ = Vt[:k]
        self.singular_values_ = S[:k]
        total_var = X.sq_sum()
        self.explained_variance_ratio_ = (S[:k] ** 2) / total_var
        self.n_components_ = k
        return self

    def transform(self, X: CSR) -> np.ndarray:
        return X.matmul(self.components_.T)

    def fit_transform(self, X: CSR) -> np.ndarray:
        self.fit(X)
        return self.transform(X)


class Encoder:
    """Text -> dense vector interface.

    Deliberately mirrors the shape of a sentence-encoder API so the LSA
    implementation can be swapped for a transformer without touching callers:

        enc = Encoder(kind="lsa", n_components=64).fit(train_docs)
        Z_train, Z_test = enc.transform(train_docs), enc.transform(test_docs)

    To use a real foundation model, replace the body of `_embed` with a call to
    the encoder and leave everything else alone.
    """

    def __init__(self, kind="lsa", n_components=64, min_df=3,
                 max_features=20000, seed=0):
        self.kind = kind
        self.n_components = n_components
        self.seed = seed
        self.tfidf = SparseTFIDF(min_df=min_df, max_features=max_features)
        self.svd = RandomizedSVD(n_components=n_components, seed=seed)

    def fit(self, docs: list[str]) -> "Encoder":
        X = self.tfidf.fit_transform(docs)
        self.sparse_train_ = X
        self.svd.fit(X)
        return self

    def transform(self, docs: list[str]) -> np.ndarray:
        return self.svd.transform(self.tfidf.transform(docs))

    def fit_transform(self, docs: list[str]) -> np.ndarray:
        self.fit(docs)
        return self.svd.transform(self.sparse_train_)

    def top_terms_by_cluster(self, clusters: np.ndarray, n_terms=8) -> dict[int, list[str]]:
        """Distinctive terms per cluster: cluster mean TF-IDF minus global mean.

        Accumulated sparsely -- one pass over the non-zeros -- so this works at
        a 20,000-term vocabulary without ever building the dense matrix.
        """
        X = self.sparse_train_
        labels = np.asarray(clusters)
        n_clusters = int(labels.max()) + 1
        d = X.shape[1]
        M = np.zeros((n_clusters, d), dtype=np.float64)
        counts = np.zeros(n_clusters, dtype=np.float64)
        for i in range(X.shape[0]):
            idx, val = X.row(i)
            if len(idx):
                M[labels[i], idx] += val
                counts[labels[i]] += 1
        M /= np.maximum(counts, 1)[:, None]
        overall = X.mean_axis0()
        inv_vocab = {i: t for t, i in self.tfidf.vocab_.items()}
        out: dict[int, list[str]] = {}
        for c in range(n_clusters):
            score = M[c] - overall
            top = np.argsort(-score)[:n_terms]
            out[c] = [inv_vocab[j] for j in top if j in inv_vocab]
        return out
