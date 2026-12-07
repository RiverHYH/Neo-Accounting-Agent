from contextlib import closing
import os
import sqlite3
import threading
import warnings
from typing import List, TypedDict

import faiss  # type: ignore
import numpy as np
import pandas as pd
from FlagEmbedding import FlagModel

from configs.prompts import EMBED
from YangDevUtils.logger import Logger


class Entry(TypedDict):
    """数据库输入项"""
    item: str | None
    category: str | None


class SearchHit(TypedDict):
    """向量检索命中项"""
    vector_id: int
    category: str | None
    distance: float


class VDbManager:
    def __init__(self, embedder_dir, dir: str, dim: int = 1024):
        """
        ZH:
            具备语义检索的结构化数据库管理系统
        EN:
            A structure database management system with semantic(vector) search feature

        Args:
            embedder_dir (str): Path to the embedding model directory.
            dir (str): Directory path to store/load the database files.
            dim (int, optional): Dimension of the vectors. Defaults to 1024.


        Raises:
            RuntimeError: If FAISS index loading or migration fails
        """
        if dim <= 0:
            raise ValueError("dim must be positive")

        self.__embedder = FlagModel(
            embedder_dir,
            query_instruction_for_retrieval=EMBED,
            use_fp16=True,
        )
        self.__dir = dir
        self.__index_path = os.path.join(dir, "db.index")
        self.__db_path = os.path.join(dir, "db.sqlite")
        self.__lock = threading.RLock()

        os.makedirs(dir, exist_ok=True)

        if os.path.isfile(self.__index_path):
            try:
                self.__index = faiss.read_index(self.__index_path)
                Logger.info("已加载FAISS索引器")
            except Exception as e:
                raise RuntimeError(f"FAISS索引器加载失败: {e}") from e
            self.__ensure_id_map()
        else:
            self.__index = faiss.IndexIDMap(faiss.IndexFlatL2(dim))
            self._persist_index()
            Logger.info(f"已初始化新的FAISS索引器\n索引器维度:{dim}")

        db_exists = os.path.isfile(self.__db_path)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL").fetchone()#Write-Ahead Logging
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS metadata (
                        vector_id INTEGER PRIMARY KEY,
                        item TEXT,
                        category TEXT
                    )
                """)

        if not db_exists:
            Logger.info("已初始化新的数据库")
        else:
            Logger.info(f"加载位于{self.__db_path}的数据库")

        self.__next_id = max(self._max_vector_id() + 1, self._max_index_id() + 1)
        Logger.info("✅数据库载入完成")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.__db_path, timeout=30)
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def _persist_index(self) -> None:
        tmp_path = f"{self.__index_path}.tmp"
        try:
            faiss.write_index(self.__index, tmp_path)
            os.replace(tmp_path, self.__index_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def __ensure_id_map(self) -> None:
        if hasattr(self.__index, "id_map"):
            return

        old_index = self.__index
        count = int(old_index.ntotal)
        dim = int(old_index.d)

        try:
            new_index = faiss.IndexIDMap(faiss.IndexFlatL2(dim))
            if count:
                vectors = old_index.reconstruct_n(0, count)
                new_index.add_with_ids(
                    np.ascontiguousarray(vectors, dtype="float32"),
                    np.arange(count, dtype=np.int64),
                )
        except Exception as e:
            raise RuntimeError("FAISS索引器迁移至IndexIDMap失败") from e

        self.__index = new_index
        self._persist_index()
        Logger.info("已将FAISS索引器迁移至IndexIDMap")

    def _max_vector_id(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COALESCE(MAX(vector_id), 0) FROM metadata").fetchone()
        return int(row[0])

    def _max_index_id(self) -> int:
        if not hasattr(self.__index, "id_map"):
            return -1
        return max(
            (int(self.__index.id_map.at(i)) for i in range(int(self.__index.ntotal))),
            default=-1,
        )

    def _position_by_id(self) -> dict[int, int]:
        return {
            int(self.__index.id_map.at(i)): i
            for i in range(int(self.__index.ntotal))
        }

    @property
    def location(self) -> str:
        """Directory of the Database"""
        return self.__dir

    @property
    def display(self) -> pd.DataFrame:
        """Display the entire database"""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT vector_id, item, category FROM metadata ORDER BY vector_id"
            ).fetchall()
        return pd.DataFrame(rows, columns=["vector_id", "item", "category"])

    # db_operations
    def db_add(self, entries: List[Entry] | Entry) -> None:
        """
        Adds entries to the vector database and metadata table.

        Args:
            entries (List[Entry]|Entry): Single entry or list of entries. Each entry
                must have a non-empty string 'item' and an optional 'category'.

        Raises:
            TypeError: If entries is neither a list nor a dict.
            ValueError: If an item is empty or the embedding shape is invalid.
        """
        if isinstance(entries, dict):
            normalized_entries: List[Entry] = [entries]
        elif isinstance(entries, list):
            normalized_entries = entries
        else:
            raise TypeError("参数entries需为 Entry 或 List[Entry]类型")

        if not normalized_entries:
            return

        prepared: List[tuple[str, str | None]] = []
        for entry in normalized_entries:
            if not isinstance(entry, dict):
                raise TypeError("参数entries需为 Entry 或 List[Entry]类型")
            item = entry.get("item")
            if not isinstance(item, str) or not item.strip():
                raise ValueError("entry['item'] must be a non-empty string")
            prepared.append((item, entry.get("category")))

        vector = np.asarray(self.__embedder.encode([item for item, _ in prepared]), dtype="float32")
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)
        vector = np.ascontiguousarray(vector, dtype="float32")
        if vector.ndim != 2 or vector.shape[0] != len(prepared) or vector.shape[1] != self.__index.d:
            raise ValueError("embedding shape mismatch")

        with self.__lock:
            start = self.__next_id
            ids = np.arange(start, start + len(prepared), dtype=np.int64)
            self.__index.add_with_ids(vector, ids)

            metadata_rows = [
                (int(vector_id), item, category)
                for vector_id, (item, category) in zip(ids, prepared)
            ]

            with closing(self._connect()) as conn:
                try:
                    conn.execute("BEGIN")
                    conn.executemany(
                        "INSERT INTO metadata (vector_id, item, category) VALUES (?, ?, ?)",
                        metadata_rows,
                    )
                    self._persist_index()
                    conn.commit()
                    self.__next_id = start + len(prepared)
                except Exception:
                    conn.rollback()
                    self.__index.remove_ids(ids)
                    self.__next_id = max(self._max_vector_id() + 1, self._max_index_id() + 1)
                    try:
                        self._persist_index()
                    except Exception:
                        Logger.info("回滚FAISS索引失败，请检查索引文件")
                    raise

    def db_search(
        self,
        query: str,
        k: int = 10,
        relevance_threshold: float = 0.4
    ) -> List[SearchHit]:
        """
        Searches the vector database for similar entries to the given query.

        Args:
            query: Input text to be vectorized and searched.
            k: Number of nearest neighbors to retrieve (default: 10).
            relevance_threshold: Maximum L2 distance for relevant results (default: 0.4).
            relavance_threshold: Deprecated alias kept for backward compatibility.

        Returns:
            List[SearchHit]: Hits with vector_id, category and L2 distance,
            ordered by distance.

        Raises:
            ValueError: If the query, k or threshold is invalid.
            UserWarning: If no results fall below the relevance threshold.
        """
        if relevance_threshold is not None:
            relevance_threshold = relevance_threshold
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if k <= 0:
            raise ValueError("k must be positive")
        if relevance_threshold < 0:
            raise ValueError("relevance_threshold must be non-negative")

        vector = np.asarray(self.__embedder.encode(query), dtype="float32")
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)
        vector = np.ascontiguousarray(vector, dtype="float32")
        if vector.ndim != 2 or vector.shape[1] != self.__index.d:
            raise ValueError("embedding shape mismatch")

        with self.__lock:
            distances, labels = self.__index.search(vector, k)

        hits: List[SearchHit] = []
        seen: set[int] = set()
        for label, distance in zip(labels[0], distances[0]):
            vector_id = int(label)
            score = float(distance)
            if vector_id < 0 or not np.isfinite(score) or score > relevance_threshold:
                continue
            if vector_id in seen:
                continue
            hits.append(SearchHit(vector_id=vector_id, category=None, distance=score))
            seen.add(vector_id)

        if not hits:
            warnings.warn(
                f"无法在{self.__db_path}中找到距离小于等于{relevance_threshold}的近似记录，"
                "请尝试扩大相关阈值",
                category=UserWarning,
                stacklevel=2,
            )
            return []

        vector_ids = [hit["vector_id"] for hit in hits]
        placeholders = ",".join("?" for _ in vector_ids)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT vector_id, category FROM metadata WHERE vector_id IN ({placeholders})",
                vector_ids,
            ).fetchall()

        category_by_id = {int(row[0]): row[1] for row in rows}
        for hit in hits:
            hit["category"] = category_by_id.get(hit["vector_id"])

        return hits

    def db_remove(self, keywords: List[str], top_k: int = 1) -> None:
        """
        Delete vectors in the FAISS index that match the given keywords.

        Args:
            keywords (List[str]): Text queries used to locate vectors to delete.
            top_k (int): Number of nearest neighbors per query to delete.

        Raises:
            ValueError: If inputs are invalid.
            RuntimeError: If a matched vector ID is missing from the index.
        """
        if not isinstance(keywords, list) or not keywords:
            raise ValueError("keywords must be a non-empty list of strings")
        if any(not isinstance(keyword, str) or not keyword.strip() for keyword in keywords):
            raise ValueError("keywords must be a non-empty list of strings")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        embeddings = np.asarray(self.__embedder.encode(keywords), dtype="float32")
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        embeddings = np.ascontiguousarray(embeddings, dtype="float32")
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] != len(keywords)
            or embeddings.shape[1] != self.__index.d
        ):
            raise ValueError("embedding shape mismatch")

        with self.__lock:
            _, labels = self.__index.search(embeddings, top_k)
            candidate_ids = sorted({int(label) for label in labels.ravel() if int(label) >= 0})
            if not candidate_ids:
                return

            position_by_id = self._position_by_id()
            missing_ids = [vector_id for vector_id in candidate_ids if vector_id not in position_by_id]
            if missing_ids:
                raise RuntimeError(f"索引中缺少待删除向量ID: {missing_ids}")

            removed_vectors = np.ascontiguousarray(
                np.vstack(
                    [self.__index.index.reconstruct(position_by_id[vector_id]) for vector_id in candidate_ids]
                ),
                dtype="float32",
            )
            id_array = np.array(candidate_ids, dtype=np.int64)

            self.__index.remove_ids(id_array)

            with closing(self._connect()) as conn:
                try:
                    conn.execute("BEGIN")
                    conn.executemany(
                        "DELETE FROM metadata WHERE vector_id = ?",
                        [(vector_id,) for vector_id in candidate_ids],
                    )
                    self._persist_index()
                    conn.commit()
                except Exception:
                    conn.rollback()
                    self.__index.add_with_ids(removed_vectors, id_array)
                    try:
                        self._persist_index()
                    except Exception:
                        Logger.info("回滚FAISS索引失败，请检查索引文件")
                    raise
