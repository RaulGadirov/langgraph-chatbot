import httpx
import streamlit as st

st.set_page_config(page_title="Raul AI Assistant", page_icon="💬", layout="centered")
st.title("💬 DOST RAG Assistant")

# --- Состояние сессии ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "pending_approval" not in st.session_state:
    st.session_state.pending_approval = False

# --- Боковая панель (настройки и управление сессией) ---
with st.sidebar:
    st.header("Настройки")
    api_url = st.text_input("URL FastAPI сервера", value="http://127.0.0.1:8000").rstrip("/")
    use_stream = st.toggle(
        "Стриминг (/chat/stream)",
        value=False,
        help="Потоковый вывод ответа. Для подтверждения действий (yes/no) лучше использовать обычный режим.",
    )

    if st.button("🔄 Новый чат", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.session_state.pending_approval = False
        st.rerun()

    st.divider()
    st.caption(f"Session ID: `{st.session_state.session_id or 'не создана'}`")

    # Проверка доступности API
    try:
        health = httpx.get(f"{api_url}/", timeout=2.0)
        if health.status_code == 200:
            st.success("API онлайн")
        else:
            st.warning(f"API ответил кодом {health.status_code}")
    except httpx.RequestError:
        st.error("API недоступен. Запустите `uvicorn app:app --reload`")

# --- Отрисовка истории сообщений ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Блок подтверждения (Human-in-the-loop: /chat/resume) ---
if st.session_state.pending_approval:
    st.info("Граф ожидает подтверждения действия.")
    col1, col2 = st.columns(2)
    decision = None

    if col1.button("✅ Разрешить (yes)", use_container_width=True):
        decision = "yes"
    if col2.button("❌ Отклонить (no)", use_container_width=True):
        decision = "no"

    if decision is not None:
        with st.spinner("Продолжаем выполнение..."):
            try:
                resp = httpx.post(
                    f"{api_url}/chat/resume",
                    json={"session_id": st.session_state.session_id, "decision": decision},
                    timeout=120.0,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                st.session_state.pending_approval = answer.startswith("⏸ PAUSED:")
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Ошибка при продолжении: {e}")
        st.rerun()

# --- Поле ввода нового сообщения ---
if prompt := st.chat_input(
    "Задайте вопрос о DOST, напишите код или просто пообщайтесь...",
    disabled=st.session_state.pending_approval,
):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {"message": prompt, "session_id": st.session_state.session_id}

    with st.chat_message("assistant"):
        if use_stream:
            def stream_chunks():
                with httpx.stream("POST", f"{api_url}/chat/stream", json=payload, timeout=120.0) as r:
                    r.raise_for_status()
                    sid = r.headers.get("X-Session-Id")
                    if sid:
                        st.session_state.session_id = sid
                    for chunk in r.iter_text():
                        if chunk:
                            yield chunk

            try:
                full_answer = st.write_stream(stream_chunks())
                st.session_state.messages.append({"role": "assistant", "content": full_answer})
            except Exception as e:
                st.error(f"Ошибка стриминга: {e}")
        else:
            with st.spinner("Думаю..."):
                try:
                    resp = httpx.post(f"{api_url}/chat", json=payload, timeout=120.0)
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state.session_id = data["session_id"]
                    answer = data["answer"]

                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})

                    if answer.startswith("⏸ PAUSED:"):
                        st.session_state.pending_approval = True
                        st.rerun()
                except Exception as e:
                    st.error(f"Ошибка запроса: {e}")
