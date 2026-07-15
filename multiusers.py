"""멀티유저 / 멀티세션 RAG 챗봇 — Supabase user 테이블 기반 인증 + 세션/벡터 저장."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ──────────────────────────────────────────────
# 경로 및 환경 변수
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
LOGO_PATH = PROJECT_ROOT / "logo.png"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
EMBEDDING_BATCH_SIZE = 10
PBKDF2_ITERATIONS = 200_000

ANSWER_FORMAT_INSTRUCTION = """
답변은 반드시 헤딩(# ## ###)을 사용하여 구조화하세요.
주요 주제는 # (H1)로, 세부 내용은 ## (H2)로, 구체적 설명은 ### (H3)로 구분하세요.
답변은 서술형으로 작성하되 존대말을 사용하세요.
완전한 문장으로 서술하세요.
구분선(---, ===, ___) 사용 금지.
취소선(~~텍스트~~) 사용 금지.
참조 표시나 출처 문구 사용 금지.
"""

RAG_SYSTEM_PROMPT = (
    "너는 매우 친절한 선생님이야. 답변은 매우 쉽게 중학생 레벨에서 이해할 수 있도록 해줘. "
    "그러나 내용은 생략하는 것 없이 모두 답을 해줘. 모르면 모른다고 답해줘. 말투는 존대말 한글로 해줘. "
    + ANSWER_FORMAT_INSTRUCTION
)

DIRECT_LLM_SYSTEM_PROMPT = (
    "당신은 친절하고 유능한 AI 어시스턴트입니다. "
    + ANSWER_FORMAT_INSTRUCTION
)

FOLLOW_UP_SYSTEM_PROMPT = (
    "사용자와 AI의 대화를 바탕으로, 사용자가 이어서 물어볼 만한 질문 3개를 생성하세요. "
    "각 질문은 한 줄로 작성하고, 번호 없이 질문만 줄바꿈으로 구분하세요. "
    "질문만 출력하고 다른 설명은 하지 마세요."
)

TITLE_SYSTEM_PROMPT = (
    "아래 첫 질문과 답변을 한글로 8~20자 이내의 짧은 세션 제목으로 요약하세요. "
    "제목만 출력하고 따옴표나 설명은 넣지 마세요."
)


# ──────────────────────────────────────────────
# 로깅
# ──────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"

    logger = logging.getLogger("multiusers")
    logger.setLevel(logging.WARNING)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.WARNING)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False

    for noisy_logger in (
        "httpx",
        "httpcore",
        "urllib3",
        "openai",
        "langchain",
        "langchain_openai",
        "supabase",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return logger


LOGGER = setup_logging()


# ──────────────────────────────────────────────
# 설정 로딩 (st.secrets 우선 → .env / os.getenv)
# ──────────────────────────────────────────────
def get_config_value(key: str) -> str:
    """Streamlit Cloud: st.secrets, 로컬: .env / 환경변수."""
    try:
        if key in st.secrets:
            value = st.secrets[key]
            if value is not None and str(value).strip():
                return str(value).strip()
    except Exception:
        pass
    return (os.getenv(key) or "").strip()


def load_runtime_config() -> dict[str, str]:
    return {
        "OPENAI_API_KEY": get_config_value("OPENAI_API_KEY"),
        "SUPABASE_URL": get_config_value("SUPABASE_URL"),
        "SUPABASE_ANON_KEY": get_config_value("SUPABASE_ANON_KEY"),
    }


def missing_config_messages(config: dict[str, str]) -> list[str]:
    messages: list[str] = []
    if not config["OPENAI_API_KEY"]:
        messages.append(
            "OPENAI_API_KEY가 설정되지 않았습니다. "
            "Streamlit secrets 또는 .env 파일을 확인해 주세요."
        )
    if not config["SUPABASE_URL"]:
        messages.append(
            "SUPABASE_URL가 설정되지 않았습니다. "
            "Streamlit secrets 또는 .env 파일을 확인해 주세요."
        )
    if not config["SUPABASE_ANON_KEY"]:
        messages.append(
            "SUPABASE_ANON_KEY가 설정되지 않았습니다. "
            "Streamlit secrets 또는 .env 파일을 확인해 주세요."
        )
    return messages


# ──────────────────────────────────────────────
# 유틸리티
# ──────────────────────────────────────────────
def remove_separators(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"~~(.+?)~~", r"\1", text, flags=re.DOTALL)
    cleaned = re.sub(r"^[\-\=_]{3,}\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_memory_context(memory: list[dict[str, str]], limit: int = 50) -> str:
    recent = memory[-limit:]
    lines: list[str] = []
    for item in recent:
        role = "사용자" if item["role"] == "user" else "어시스턴트"
        lines.append(f"{role}: {item['content']}")
    return "\n".join(lines)


def append_follow_up_section(answer: str, follow_up_questions: list[str]) -> str:
    section_lines = ["### 💡 다음에 물어볼 수 있는 질문들"]
    for idx, question in enumerate(follow_up_questions[:3], start=1):
        section_lines.append(f"{idx}. {question.strip()}")
    return f"{answer.rstrip()}\n\n" + "\n".join(section_lines)


def parse_follow_up_questions(raw_text: str) -> list[str]:
    questions: list[str] = []
    for line in raw_text.splitlines():
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line.strip())
        if cleaned:
            questions.append(cleaned)
    return questions[:3]


# ──────────────────────────────────────────────
# 비밀번호 해시 (평문 저장 금지)
# ──────────────────────────────────────────────
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest.hex()}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        algorithm, iterations_str, salt, stored_hex = password_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_str)
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        )
        return hmac.compare_digest(digest.hex(), stored_hex)
    except Exception:
        return False


# ──────────────────────────────────────────────
# Supabase 클라이언트
# ──────────────────────────────────────────────
@st.cache_resource
def get_supabase_client(supabase_url: str, supabase_anon_key: str) -> Client | None:
    if not supabase_url or not supabase_anon_key:
        return None
    try:
        return create_client(supabase_url, supabase_anon_key)
    except Exception as exc:
        LOGGER.error("Supabase 클라이언트 생성 실패: %s", exc)
        return None


# ──────────────────────────────────────────────
# 사용자 인증 (public."user" 테이블 — Supabase Auth 미사용)
# ──────────────────────────────────────────────
def find_user_by_login_id(client: Client, login_id: str) -> dict[str, Any] | None:
    response = (
        client.table("user")
        .select("id, login_id, password_hash, created_at")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if not response.data:
        return None
    return response.data[0]


def register_user(client: Client, login_id: str, password: str) -> tuple[dict[str, Any] | None, str | None]:
    login_id = login_id.strip()
    if not login_id:
        return None, "로그인 ID를 입력해 주세요."
    if len(login_id) < 3:
        return None, "로그인 ID는 3자 이상이어야 합니다."
    if len(password) < 4:
        return None, "비밀번호는 4자 이상이어야 합니다."

    existing = find_user_by_login_id(client, login_id)
    if existing:
        return None, "이미 사용 중인 로그인 ID입니다."

    try:
        response = (
            client.table("user")
            .insert(
                {
                    "login_id": login_id,
                    "password_hash": hash_password(password),
                }
            )
            .execute()
        )
        if not response.data:
            return None, "회원가입에 실패했습니다. 다시 시도해 주세요."
        user = response.data[0]
        return {
            "id": user["id"],
            "login_id": user["login_id"],
        }, None
    except Exception as exc:
        LOGGER.error("회원가입 실패: %s", exc)
        return None, f"회원가입 중 오류가 발생했습니다: {exc}"


def authenticate_user(
    client: Client,
    login_id: str,
    password: str,
) -> tuple[dict[str, Any] | None, str | None]:
    login_id = login_id.strip()
    if not login_id or not password:
        return None, "로그인 ID와 비밀번호를 입력해 주세요."

    try:
        user = find_user_by_login_id(client, login_id)
        if not user or not verify_password(password, user.get("password_hash", "")):
            return None, "로그인 ID 또는 비밀번호가 올바르지 않습니다."
        return {"id": user["id"], "login_id": user["login_id"]}, None
    except Exception as exc:
        LOGGER.error("로그인 실패: %s", exc)
        return None, f"로그인 중 오류가 발생했습니다: {exc}"


def current_user_id() -> str | None:
    user = st.session_state.get("current_user")
    if not user:
        return None
    return user.get("id")


# ──────────────────────────────────────────────
# 세션 CRUD (항상 user_id 필터)
# ──────────────────────────────────────────────
def fetch_session_list(client: Client, user_id: str) -> list[dict[str, Any]]:
    response = (
        client.table("chat_sessions")
        .select("id, title, processed_files, created_at, updated_at, user_id")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return response.data or []


def ensure_session_row(
    client: Client,
    session_id: str,
    user_id: str,
    title: str = "새 세션",
    processed_files: list[str] | None = None,
) -> None:
    existing = (
        client.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    if existing.data:
        return

    client.table("chat_sessions").insert(
        {
            "id": session_id,
            "user_id": user_id,
            "title": title,
            "processed_files": processed_files or [],
        }
    ).execute()


def replace_session_messages(
    client: Client,
    session_id: str,
    user_id: str,
    chat_history: list[dict[str, str]],
) -> None:
    (
        client.table("chat_messages")
        .delete()
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .execute()
    )
    if not chat_history:
        return

    rows = [
        {
            "session_id": session_id,
            "user_id": user_id,
            "role": message["role"],
            "content": message["content"],
        }
        for message in chat_history
        if message.get("role") in ("user", "assistant") and message.get("content")
    ]
    if rows:
        client.table("chat_messages").insert(rows).execute()


def update_session_meta(
    client: Client,
    session_id: str,
    user_id: str,
    title: str | None = None,
    processed_files: list[str] | None = None,
) -> None:
    payload: dict[str, Any] = {"updated_at": datetime.utcnow().isoformat()}
    if title is not None:
        payload["title"] = title
    if processed_files is not None:
        payload["processed_files"] = processed_files
    (
        client.table("chat_sessions")
        .update(payload)
        .eq("id", session_id)
        .eq("user_id", user_id)
        .execute()
    )


def load_session_from_db(
    client: Client,
    session_id: str,
    user_id: str,
) -> dict[str, Any] | None:
    session_resp = (
        client.table("chat_sessions")
        .select("id, title, processed_files, created_at, updated_at, user_id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    if not session_resp.data:
        return None

    messages_resp = (
        client.table("chat_messages")
        .select("role, content, created_at")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .order("created_at")
        .execute()
    )
    session = session_resp.data[0]
    session["messages"] = messages_resp.data or []
    return session


def delete_session_from_db(client: Client, session_id: str, user_id: str) -> None:
    (
        client.table("chat_sessions")
        .delete()
        .eq("id", session_id)
        .eq("user_id", user_id)
        .execute()
    )


def session_belongs_to_user(client: Client, session_id: str, user_id: str) -> bool:
    response = (
        client.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    return bool(response.data)


def copy_vector_documents(
    client: Client,
    source_session_id: str,
    target_session_id: str,
    user_id: str,
) -> None:
    if not session_belongs_to_user(client, source_session_id, user_id):
        return
    if not session_belongs_to_user(client, target_session_id, user_id):
        return

    rows_resp = (
        client.table("vector_documents")
        .select("content, metadata, embedding, file_name")
        .eq("session_id", source_session_id)
        .execute()
    )
    rows = rows_resp.data or []
    if not rows:
        return

    payload = [
        {
            "content": row["content"],
            "metadata": row.get("metadata") or {},
            "embedding": row.get("embedding"),
            "file_name": row["file_name"],
            "session_id": target_session_id,
        }
        for row in rows
        if row.get("file_name") and row.get("content")
    ]
    for start in range(0, len(payload), EMBEDDING_BATCH_SIZE):
        batch = payload[start : start + EMBEDDING_BATCH_SIZE]
        client.table("vector_documents").insert(batch).execute()


def list_vector_file_names(client: Client, session_id: str, user_id: str) -> list[str]:
    if not session_belongs_to_user(client, session_id, user_id):
        return []
    response = (
        client.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .execute()
    )
    names = sorted({row["file_name"] for row in (response.data or []) if row.get("file_name")})
    return names


# ──────────────────────────────────────────────
# LLM / 임베딩 / RAG
# ──────────────────────────────────────────────
def get_llm(openai_api_key: str, temperature: float = 0.7) -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_NAME,
        temperature=temperature,
        openai_api_key=openai_api_key,
    )


def get_embeddings(openai_api_key: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(openai_api_key=openai_api_key)


def generate_session_title(
    llm: ChatOpenAI,
    question: str,
    answer: str,
) -> str:
    try:
        messages = [
            SystemMessage(content=TITLE_SYSTEM_PROMPT),
            HumanMessage(content=f"질문:\n{question}\n\n답변:\n{answer[:1200]}"),
        ]
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        title = remove_separators(str(content)).splitlines()[0].strip()
        title = re.sub(r'^["\'「『]|["\'」』]$', "", title)
        return title[:40] if title else "새 세션"
    except Exception as exc:
        LOGGER.warning("세션 제목 생성 실패: %s", exc)
        return "새 세션"


def generate_follow_up_questions(llm: ChatOpenAI, user_query: str, answer: str) -> list[str]:
    try:
        messages = [
            SystemMessage(content=FOLLOW_UP_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"사용자 질문:\n{user_query}\n\n"
                    f"AI 답변:\n{answer}\n\n"
                    "위 대화를 바탕으로 후속 질문 3개를 생성하세요."
                )
            ),
        ]
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        questions = parse_follow_up_questions(str(content))
        while len(questions) < 3:
            questions.append("이 주제에 대해 더 자세히 설명해 주실 수 있나요?")
        return questions[:3]
    except Exception as exc:
        LOGGER.warning("후속 질문 생성 실패: %s", exc)
        return [
            "이 내용을 더 쉽게 설명해 주실 수 있나요?",
            "관련된 다른 주제도 알려 주실 수 있나요?",
            "실생활에서 어떻게 활용할 수 있나요?",
        ]


def stream_llm_response(llm: ChatOpenAI, messages: list[Any], placeholder: Any) -> str:
    full_response = ""
    for chunk in llm.stream(messages):
        piece = chunk.content if hasattr(chunk, "content") else str(chunk)
        if isinstance(piece, list):
            piece = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in piece
            )
        if piece:
            full_response += piece
            placeholder.markdown(remove_separators(full_response))
    return remove_separators(full_response)


def retrieve_documents(
    client: Client,
    session_id: str,
    user_id: str,
    query: str,
    openai_api_key: str,
    k: int = 10,
) -> list[Document]:
    if not session_belongs_to_user(client, session_id, user_id):
        return []

    embeddings = get_embeddings(openai_api_key)
    query_embedding = embeddings.embed_query(query)

    try:
        response = client.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_threshold": 0.0,
                "match_count": k,
                "filter_session_id": session_id,
            },
        ).execute()
        rows = response.data or []
        return [
            Document(
                page_content=row["content"],
                metadata={
                    **(row.get("metadata") or {}),
                    "file_name": row.get("file_name"),
                    "session_id": row.get("session_id"),
                    "similarity": row.get("similarity"),
                },
            )
            for row in rows
            if row.get("content")
        ]
    except Exception as exc:
        LOGGER.warning("RPC 검색 실패, 대체 조회 사용: %s", exc)

    fallback = (
        client.table("vector_documents")
        .select("content, metadata, file_name, session_id")
        .eq("session_id", session_id)
        .limit(k)
        .execute()
    )
    return [
        Document(
            page_content=row["content"],
            metadata={
                **(row.get("metadata") or {}),
                "file_name": row.get("file_name"),
                "session_id": row.get("session_id"),
            },
        )
        for row in (fallback.data or [])
        if row.get("content")
    ]


def process_pdf_files_to_supabase(
    client: Client,
    uploaded_files: list[Any],
    session_id: str,
    user_id: str,
    openai_api_key: str,
) -> tuple[list[str], str | None]:
    if not openai_api_key:
        return [], "OPENAI_API_KEY가 설정되지 않았습니다."

    ensure_session_row(client, session_id, user_id)
    embeddings = get_embeddings(openai_api_key)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    processed_names: list[str] = []

    for uploaded_file in uploaded_files:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            if not docs:
                return [], f"'{uploaded_file.name}'에서 텍스트를 추출하지 못했습니다."

            chunks = splitter.split_documents(docs)
            for chunk in chunks:
                chunk.metadata = dict(chunk.metadata or {})
                chunk.metadata["file_name"] = uploaded_file.name
                chunk.metadata["session_id"] = session_id
                chunk.metadata["user_id"] = user_id

            texts = [chunk.page_content for chunk in chunks]
            for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
                batch_texts = texts[start : start + EMBEDDING_BATCH_SIZE]
                batch_chunks = chunks[start : start + EMBEDDING_BATCH_SIZE]
                vectors = embeddings.embed_documents(batch_texts)

                rows = []
                for text, vector, chunk in zip(batch_texts, vectors, batch_chunks):
                    file_name = chunk.metadata.get("file_name") or uploaded_file.name
                    rows.append(
                        {
                            "content": text,
                            "metadata": chunk.metadata,
                            "embedding": vector,
                            "file_name": file_name,
                            "session_id": session_id,
                        }
                    )
                client.table("vector_documents").insert(rows).execute()

            processed_names.append(uploaded_file.name)
        except Exception as exc:
            LOGGER.error("PDF 처리 실패 (%s): %s", uploaded_file.name, exc)
            return [], f"'{uploaded_file.name}' 파일 처리 중 오류가 발생했습니다: {exc}"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    return processed_names, None


def generate_direct_llm_answer(
    llm: ChatOpenAI,
    user_query: str,
    conversation_memory: list[dict[str, str]],
    placeholder: Any,
) -> str:
    memory_context = format_memory_context(conversation_memory)
    messages = [
        SystemMessage(content=DIRECT_LLM_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"현재 질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


def generate_rag_answer(
    llm: ChatOpenAI,
    client: Client,
    session_id: str,
    user_id: str,
    user_query: str,
    conversation_memory: list[dict[str, str]],
    openai_api_key: str,
    placeholder: Any,
) -> str:
    docs = retrieve_documents(
        client, session_id, user_id, user_query, openai_api_key, k=10
    )
    context = "\n\n".join(doc.page_content for doc in docs) if docs else "(관련 문서를 찾지 못했습니다.)"
    memory_context = format_memory_context(conversation_memory)

    messages = [
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"참고 문서:\n{context}\n\n"
                f"질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


# ──────────────────────────────────────────────
# 세션 저장 / 로드 비즈니스 로직
# ──────────────────────────────────────────────
def auto_save_current_session(
    client: Client,
    user_id: str,
    openai_api_key: str,
    generate_title: bool = False,
) -> str | None:
    try:
        session_id = st.session_state.current_session_id
        ensure_session_row(
            client,
            session_id,
            user_id,
            title=st.session_state.session_title or "새 세션",
            processed_files=st.session_state.processed_files,
        )

        title = st.session_state.session_title or "새 세션"
        if generate_title and st.session_state.chat_history:
            users = [m for m in st.session_state.chat_history if m["role"] == "user"]
            assistants = [m for m in st.session_state.chat_history if m["role"] == "assistant"]
            if users and assistants and (title == "새 세션" or not title):
                llm = get_llm(openai_api_key, temperature=0.3)
                title = generate_session_title(llm, users[0]["content"], assistants[0]["content"])
                st.session_state.session_title = title

        replace_session_messages(client, session_id, user_id, st.session_state.chat_history)
        update_session_meta(
            client,
            session_id,
            user_id,
            title=title,
            processed_files=st.session_state.processed_files,
        )
        st.session_state.session_list = fetch_session_list(client, user_id)
        st.session_state.has_vectordb = bool(
            list_vector_file_names(client, session_id, user_id)
            or st.session_state.processed_files
        )
        return None
    except Exception as exc:
        LOGGER.error("자동 저장 실패: %s", exc)
        return f"세션 자동 저장 중 오류가 발생했습니다: {exc}"


def insert_session_snapshot(
    client: Client,
    user_id: str,
    openai_api_key: str,
) -> tuple[str | None, str | None]:
    try:
        if not st.session_state.chat_history and not st.session_state.processed_files:
            return None, "저장할 대화 또는 파일이 없습니다."

        source_session_id = st.session_state.current_session_id
        new_session_id = str(uuid.uuid4())

        title = "새 세션"
        users = [m for m in st.session_state.chat_history if m["role"] == "user"]
        assistants = [m for m in st.session_state.chat_history if m["role"] == "assistant"]
        if users and assistants and openai_api_key:
            llm = get_llm(openai_api_key, temperature=0.3)
            title = generate_session_title(llm, users[0]["content"], assistants[0]["content"])

        # 원본 세션이 아직 DB에 없을 수 있으므로 먼저 보장한 뒤 복사한다.
        ensure_session_row(
            client,
            source_session_id,
            user_id,
            title=st.session_state.session_title or "새 세션",
            processed_files=st.session_state.processed_files,
        )
        replace_session_messages(
            client, source_session_id, user_id, st.session_state.chat_history
        )

        client.table("chat_sessions").insert(
            {
                "id": new_session_id,
                "user_id": user_id,
                "title": title,
                "processed_files": st.session_state.processed_files,
            }
        ).execute()
        replace_session_messages(client, new_session_id, user_id, st.session_state.chat_history)
        copy_vector_documents(client, source_session_id, new_session_id, user_id)

        st.session_state.current_session_id = new_session_id
        st.session_state.session_title = title
        st.session_state.session_list = fetch_session_list(client, user_id)
        st.session_state.selected_session_id = new_session_id
        st.session_state.session_selector = new_session_id
        return new_session_id, None
    except Exception as exc:
        LOGGER.error("세션 INSERT 실패: %s", exc)
        return None, f"세션 저장 중 오류가 발생했습니다: {exc}"


def apply_loaded_session(session: dict[str, Any]) -> None:
    messages = session.get("messages") or []
    chat_history = [
        {"role": row["role"], "content": row["content"]}
        for row in messages
        if row.get("role") in ("user", "assistant")
    ]
    processed = session.get("processed_files") or []
    if isinstance(processed, str):
        processed = [processed]

    st.session_state.current_session_id = session["id"]
    st.session_state.session_title = session.get("title") or "새 세션"
    st.session_state.chat_history = chat_history
    st.session_state.conversation_memory = chat_history[-50:]
    st.session_state.processed_files = list(processed)
    st.session_state.selected_session_id = session["id"]
    st.session_state.session_selector = session["id"]
    st.session_state.has_vectordb = bool(processed)


def reset_screen_state() -> None:
    st.session_state.current_session_id = str(uuid.uuid4())
    st.session_state.session_title = "새 세션"
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_files = []
    st.session_state.has_vectordb = False
    st.session_state.selected_session_id = ""
    st.session_state.session_selector = ""
    st.session_state.vectordb_file_names = []


def clear_auth_and_chat_state() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def update_conversation_memory(
    user_query: str,
    assistant_answer: str,
    conversation_memory: list[dict[str, str]],
) -> None:
    conversation_memory.append({"role": "user", "content": user_query})
    conversation_memory.append({"role": "assistant", "content": assistant_answer})
    if len(conversation_memory) > 50:
        del conversation_memory[:-50]


# ──────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        h1 { color: #ff69b4 !important; font-size: 1.9rem !important; }
        h2 { color: #ffd700 !important; font-size: 1.6rem !important; }
        h3 { color: #1f77b4 !important; font-size: 1.35rem !important; }

        div[data-testid="stChatMessage"] {
            border-radius: 12px;
            padding: 0.5rem 0.75rem;
            margin-bottom: 0.75rem;
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li,
        div[data-testid="stChatMessage"] span,
        div[data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] {
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatInput"] textarea {
            font-size: 1.2rem !important;
        }

        div.stButton > button {
            background-color: #ff69b4 !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
        }

        div.stButton > button:hover {
            background-color: #ff85c1 !important;
            color: white !important;
        }

        .ena-header-title {
            text-align: center !important;
            font-size: 2.4rem !important;
            line-height: 1.1 !important;
            font-weight: 700 !important;
            margin: 0.5rem 0 1rem 0 !important;
        }

        .ena-header-title .ena-blue {
            color: #1f77b4 !important;
            font-size: 2.4rem !important;
        }

        .ena-header-title .ena-gold {
            color: #ffd700 !important;
            font-size: 2.4rem !important;
        }

        .auth-card {
            max-width: 420px;
            margin: 1.5rem auto;
            padding: 1.5rem;
            border-radius: 12px;
            background: rgba(255, 105, 180, 0.06);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    left_col, center_col, right_col = st.columns([1, 2, 1])

    with left_col:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("## 📚")

    with center_col:
        st.markdown(
            """
            <div class="ena-header-title">
                <span class="ena-blue">ENA</span>
                <span class="ena-gold"> RAG 챗봇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.empty()


def init_session_state(client: Client | None, user_id: str | None) -> None:
    defaults = {
        "current_session_id": str(uuid.uuid4()),
        "session_title": "새 세션",
        "chat_history": [],
        "conversation_memory": [],
        "processed_files": [],
        "has_vectordb": False,
        "session_list": [],
        "selected_session_id": "",
        "vectordb_file_names": [],
        "rag_option": "RAG 사용",
        "initialized": True,
        "auth_mode": "login",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if client is not None and user_id and not st.session_state.session_list:
        try:
            st.session_state.session_list = fetch_session_list(client, user_id)
        except Exception as exc:
            LOGGER.warning("세션 목록 로드 실패: %s", exc)


def render_auth_page(client: Client | None) -> None:
    render_header()
    st.markdown("### 로그인 / 회원가입")
    st.caption("Supabase Auth가 아닌 앱의 user 테이블로 계정을 관리합니다.")

    if client is None:
        st.error("Supabase 연결이 필요합니다. SUPABASE_URL / SUPABASE_ANON_KEY를 확인해 주세요.")
        return

    mode = st.radio(
        "모드 선택",
        ["로그인", "회원가입"],
        horizontal=True,
        index=0 if st.session_state.get("auth_mode", "login") == "login" else 1,
    )
    st.session_state.auth_mode = "login" if mode == "로그인" else "signup"

    with st.form("auth_form", clear_on_submit=False):
        login_id = st.text_input("로그인 ID", max_chars=50)
        password = st.text_input("비밀번호", type="password", max_chars=100)
        submitted = st.form_submit_button(
            "로그인" if mode == "로그인" else "회원가입",
            use_container_width=True,
        )

    if not submitted:
        return

    if mode == "로그인":
        user, error = authenticate_user(client, login_id, password)
    else:
        user, error = register_user(client, login_id, password)

    if error:
        st.error(error)
        return

    st.session_state.current_user = user
    reset_screen_state()
    st.session_state.session_list = fetch_session_list(client, user["id"])
    st.success(f"{user['login_id']}님, 환영합니다!")
    st.rerun()


def render_chat_history() -> None:
    for message in st.session_state.chat_history:
        role = "user" if message["role"] == "user" else "assistant"
        with st.chat_message(role):
            st.markdown(message["content"])


def on_session_select() -> None:
    selected = st.session_state.get("session_selector")
    if not selected:
        return
    user_id = current_user_id()
    if not user_id:
        st.session_state._sidebar_error = "로그인이 필요합니다."
        return

    config = load_runtime_config()
    client = get_supabase_client(config["SUPABASE_URL"], config["SUPABASE_ANON_KEY"])
    if client is None:
        st.session_state._sidebar_error = "Supabase 연결 정보가 없습니다."
        return
    try:
        session = load_session_from_db(client, selected, user_id)
        if session:
            apply_loaded_session(session)
            names = list_vector_file_names(client, selected, user_id)
            st.session_state.has_vectordb = bool(names or st.session_state.processed_files)
            st.session_state.vectordb_file_names = names
        else:
            st.session_state._sidebar_error = "선택한 세션을 찾을 수 없습니다."
    except Exception as exc:
        LOGGER.error("세션 자동 로드 실패: %s", exc)
        st.session_state._sidebar_error = f"세션 로드 중 오류: {exc}"


def render_sidebar(client: Client | None, openai_api_key: str, user_id: str) -> str:
    st.sidebar.header("⚙️ 설정")

    user = st.session_state.get("current_user") or {}
    st.sidebar.markdown(f"**로그인:** `{user.get('login_id', '-')}`")
    st.sidebar.markdown(f"**LLM 모델:** `{MODEL_NAME}`")

    if st.sidebar.button("로그아웃", use_container_width=True):
        clear_auth_and_chat_state()
        st.rerun()

    rag_option = st.sidebar.radio(
        "RAG (PDF 검색) 선택",
        ["사용 안 함", "RAG 사용"],
        index=1 if st.session_state.rag_option == "RAG 사용" else 0,
    )
    st.session_state.rag_option = rag_option

    uploaded_files = st.sidebar.file_uploader(
        "PDF 파일 업로드",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.sidebar.button("파일 처리하기"):
        if client is None:
            st.sidebar.error("Supabase 연결이 필요합니다.")
        elif not uploaded_files:
            st.sidebar.warning("업로드할 PDF 파일을 선택해 주세요.")
        elif not openai_api_key:
            st.sidebar.error("OPENAI_API_KEY가 설정되지 않았습니다.")
        else:
            with st.sidebar.spinner("PDF 파일을 처리하는 중..."):
                processed_names, error_message = process_pdf_files_to_supabase(
                    client,
                    uploaded_files,
                    st.session_state.current_session_id,
                    user_id,
                    openai_api_key,
                )
            if error_message:
                st.sidebar.error(error_message)
            else:
                merged = list(dict.fromkeys(st.session_state.processed_files + processed_names))
                st.session_state.processed_files = merged
                st.session_state.has_vectordb = True
                save_error = auto_save_current_session(
                    client, user_id, openai_api_key, generate_title=False
                )
                if save_error:
                    st.sidebar.warning(save_error)
                else:
                    st.sidebar.success(f"{len(processed_names)}개 PDF 처리 및 세션 자동 저장 완료")

    if st.session_state.processed_files:
        st.sidebar.write("처리된 파일:")
        for file_name in st.session_state.processed_files:
            st.sidebar.write(f"- {file_name}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("💾 세션 관리")

    session_options = {"": "(세션 선택)"}
    for item in st.session_state.session_list:
        label = f"{item.get('title') or '제목 없음'} ({str(item['id'])[:8]})"
        session_options[item["id"]] = label

    if "session_selector" not in st.session_state:
        selected = st.session_state.selected_session_id
        st.session_state.session_selector = (
            selected if selected in session_options else ""
        )
    elif st.session_state.session_selector not in session_options:
        st.session_state.session_selector = ""

    st.sidebar.selectbox(
        "세션 선택",
        options=list(session_options.keys()),
        format_func=lambda key: session_options.get(key, key),
        key="session_selector",
        on_change=on_session_select,
    )

    if st.session_state.get("_sidebar_error"):
        st.sidebar.error(st.session_state._sidebar_error)
        st.session_state._sidebar_error = ""

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("세션저장", use_container_width=True):
            if client is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            else:
                _, error = insert_session_snapshot(client, user_id, openai_api_key)
                if error:
                    st.sidebar.error(error)
                else:
                    st.sidebar.success(
                        f"세션이 INSERT 저장되었습니다: {st.session_state.session_title}"
                    )
                    st.rerun()

        if st.button("세션삭제", use_container_width=True):
            if client is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            else:
                target_id = st.session_state.selected_session_id or st.session_state.current_session_id
                try:
                    delete_session_from_db(client, target_id, user_id)
                    st.session_state.session_list = fetch_session_list(client, user_id)
                    reset_screen_state()
                    st.sidebar.success("세션이 삭제되었습니다.")
                    st.rerun()
                except Exception as exc:
                    st.sidebar.error(f"세션 삭제 실패: {exc}")

    with col2:
        if st.button("세션로드", use_container_width=True):
            if client is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            elif not st.session_state.session_selector:
                st.sidebar.warning("로드할 세션을 선택해 주세요.")
            else:
                try:
                    session = load_session_from_db(
                        client, st.session_state.session_selector, user_id
                    )
                    if not session:
                        st.sidebar.error("세션을 찾을 수 없습니다.")
                    else:
                        apply_loaded_session(session)
                        names = list_vector_file_names(client, session["id"], user_id)
                        st.session_state.vectordb_file_names = names
                        st.session_state.has_vectordb = bool(
                            names or st.session_state.processed_files
                        )
                        st.sidebar.success(f"세션 로드 완료: {session.get('title')}")
                        st.rerun()
                except Exception as exc:
                    st.sidebar.error(f"세션 로드 실패: {exc}")

        if st.button("화면초기화", use_container_width=True):
            reset_screen_state()
            st.sidebar.info("화면이 초기화되었습니다. DB의 기존 세션은 유지됩니다.")
            st.rerun()

    if st.sidebar.button("vectordb", use_container_width=True):
        if client is None:
            st.sidebar.error("Supabase 연결이 필요합니다.")
        else:
            try:
                names = list_vector_file_names(
                    client, st.session_state.current_session_id, user_id
                )
                st.session_state.vectordb_file_names = names
                if names:
                    st.sidebar.success("현재 VectorDB 파일 목록")
                    for name in names:
                        st.sidebar.write(f"- {name}")
                else:
                    st.sidebar.info("현재 세션의 VectorDB에 저장된 파일이 없습니다.")
            except Exception as exc:
                st.sidebar.error(f"VectorDB 조회 실패: {exc}")

    if st.session_state.vectordb_file_names:
        st.sidebar.caption("최근 VectorDB 조회 결과")
        for name in st.session_state.vectordb_file_names:
            st.sidebar.write(f"• {name}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("현재 설정")
    st.sidebar.text(f"모델: {MODEL_NAME}")
    st.sidebar.text(f"RAG: {rag_option}")
    st.sidebar.text(f"사용자: {user.get('login_id', '-')}")
    st.sidebar.text(f"세션: {st.session_state.session_title}")
    st.sidebar.text(f"세션 ID: {st.session_state.current_session_id[:8]}...")
    st.sidebar.text(f"처리된 파일 수: {len(st.session_state.processed_files)}")
    st.sidebar.text(f"대화 기록 수: {len(st.session_state.chat_history)}")
    st.sidebar.text(f"저장된 세션 수: {len(st.session_state.session_list)}")

    return rag_option


def handle_user_input(
    user_query: str,
    rag_option: str,
    client: Client | None,
    user_id: str,
    openai_api_key: str,
) -> None:
    st.session_state.chat_history.append({"role": "user", "content": user_query})

    with st.chat_message("user"):
        st.markdown(user_query)

    if not openai_api_key:
        error_message = (
            "⚠️ OPENAI_API_KEY가 설정되지 않았습니다.\n\n"
            "Streamlit secrets 또는 .env에 API 키를 설정한 뒤 다시 시도해 주세요."
        )
        st.session_state.chat_history.append({"role": "assistant", "content": error_message})
        update_conversation_memory(
            user_query, error_message, st.session_state.conversation_memory
        )
        with st.chat_message("assistant"):
            st.error(error_message)
        return

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            llm = get_llm(openai_api_key)
            if rag_option == "RAG 사용":
                if client is None:
                    warning_message = "⚠️ Supabase 연결이 없어 RAG를 사용할 수 없습니다."
                    placeholder.warning(warning_message)
                    final_answer = warning_message
                elif not st.session_state.has_vectordb and not st.session_state.processed_files:
                    names = list_vector_file_names(
                        client, st.session_state.current_session_id, user_id
                    )
                    if not names:
                        warning_message = (
                            "⚠️ RAG를 사용하려면 먼저 PDF 파일을 업로드하고 "
                            "'파일 처리하기' 버튼을 눌러 주세요."
                        )
                        placeholder.warning(warning_message)
                        final_answer = warning_message
                    else:
                        st.session_state.has_vectordb = True
                        st.session_state.processed_files = list(
                            dict.fromkeys(st.session_state.processed_files + names)
                        )
                        final_answer = generate_rag_answer(
                            llm=llm,
                            client=client,
                            session_id=st.session_state.current_session_id,
                            user_id=user_id,
                            user_query=user_query,
                            conversation_memory=st.session_state.conversation_memory,
                            openai_api_key=openai_api_key,
                            placeholder=placeholder,
                        )
                else:
                    final_answer = generate_rag_answer(
                        llm=llm,
                        client=client,
                        session_id=st.session_state.current_session_id,
                        user_id=user_id,
                        user_query=user_query,
                        conversation_memory=st.session_state.conversation_memory,
                        openai_api_key=openai_api_key,
                        placeholder=placeholder,
                    )
            else:
                final_answer = generate_direct_llm_answer(
                    llm=llm,
                    user_query=user_query,
                    conversation_memory=st.session_state.conversation_memory,
                    placeholder=placeholder,
                )

            st.session_state.chat_history.append(
                {"role": "assistant", "content": final_answer}
            )
            update_conversation_memory(
                user_query, final_answer, st.session_state.conversation_memory
            )

            if client is not None:
                save_error = auto_save_current_session(
                    client, user_id, openai_api_key, generate_title=True
                )
                if save_error:
                    st.warning(save_error)

        except Exception as exc:
            LOGGER.error("답변 생성 중 오류: %s", exc)
            friendly_message = (
                "답변 생성 중 오류가 발생했습니다. "
                "잠시 후 다시 시도해 주세요."
            )
            st.session_state.chat_history.append(
                {"role": "assistant", "content": friendly_message}
            )
            update_conversation_memory(
                user_query, friendly_message, st.session_state.conversation_memory
            )
            placeholder.error(friendly_message)


def main() -> None:
    st.set_page_config(
        page_title="ENA RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )

    inject_custom_css()
    config = load_runtime_config()
    client = get_supabase_client(config["SUPABASE_URL"], config["SUPABASE_ANON_KEY"])

    for msg in missing_config_messages(config):
        st.warning(msg)

    init_session_state(client, current_user_id())

    if not st.session_state.get("current_user"):
        render_auth_page(client)
        return

    user_id = current_user_id()
    if not user_id:
        render_auth_page(client)
        return

    render_header()
    rag_option = render_sidebar(client, config["OPENAI_API_KEY"], user_id)
    render_chat_history()

    user_query = st.chat_input("메시지를 입력하세요...")
    if user_query:
        handle_user_input(
            user_query,
            rag_option,
            client,
            user_id,
            config["OPENAI_API_KEY"],
        )


if __name__ == "__main__":
    main()
