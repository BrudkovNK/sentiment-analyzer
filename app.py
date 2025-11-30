import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import json
import os
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import gdown
import time

# ==================== КОНФИГУРАЦИЯ ====================
MODEL_DIR = "./model"
MODEL_URL = "https://drive.google.com/uc?id=1Rv6Mo668KzEXaTO56M597SEQQt8TNvLS"


# ==================== ЗАГРУЗКА МОДЕЛИ ====================
def download_model():
    """Скачивает веса модели если их нет"""
    model_path = os.path.join(MODEL_DIR, "pytorch_model.bin")
    if not os.path.exists(model_path):
        with st.spinner("📥 Загружаем модель с Google Drive... Это займет 1-2 минуты"):
            try:
                os.makedirs(MODEL_DIR, exist_ok=True)
                gdown.download(MODEL_URL, model_path, quiet=False)
                st.success("✅ Модель загружена!")
                return True
            except Exception as e:
                st.error(f"❌ Ошибка загрузки модели: {e}")
                return False
    return True


@st.cache_resource
def load_model():
    """Загружает модель и токенизатор"""
    try:
        if not download_model():
            return None, None

        with st.spinner("🔄 Загружаем модель в память..."):
            model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_DIR,
                local_files_only=True
            )
            tokenizer = AutoTokenizer.from_pretrained(
                MODEL_DIR,
                local_files_only=True
            )
        return model, tokenizer
    except Exception as e:
        st.error(f"❌ Ошибка загрузки модели: {e}")
        return None, None


# ==================== ИНИЦИАЛИЗАЦИЯ ====================
def init_session_state():
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'theme' not in st.session_state:
        st.session_state.theme = "light"
    if 'language' not in st.session_state:
        st.session_state.language = "ru"
    if 'chat_messages' not in st.session_state:
        st.session_state.chat_messages = []
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "chat"
    if 'processed_files' not in st.session_state:
        st.session_state.processed_files = set()
    if 'model' not in st.session_state:
        st.session_state.model, st.session_state.tokenizer = load_model()


TEXTS = {
    "ru": {
        "title": "Анализатор тональности отзывов",
        "welcome": "Добро пожаловать!",
        "welcome_message": "Загрузите файл с отзывами или введите текст для анализа тональности.",
        "average_sentiment": "Средняя оценка тональности",
        "upload_file": "Загрузите файл для анализа",
        "enter_message": "Введите сообщение...",
        "enter_review": "Введите текст отзыва или сообщение...",
        "send": "Отправить",
        "analyze_text": "Анализировать текст",
        "upload_file_btn": "Загрузить файл",
        "file_formats": "Поддерживаемые форматы: TXT, CSV, JSON",
        "analysis_complete": "Анализ завершен!",
        "sentiment": "Тональность",
        "score": "Оценка",
        "file_processed": "Файл обработан!",
        "positive": "позитивных",
        "neutral": "нейтральных",
        "negative": "негативных",
        "deep_analysis": "Глубокий анализ",
        "select_analysis": "Выберите анализ для просмотра:",
        "average_score": "Средняя оценка",
        "median": "Медиана",
        "std_dev": "Стандартное отклонение",
        "total_reviews": "Всего отзывов",
        "detailed_results": "Детальные результаты",
        "settings": "Настройки",
        "appearance": "Внешний вид",
        "theme": "Тема",
        "language": "Язык",
        "russian": "Русский",
        "english": "English",
        "japanese": "日本語",
        "save_settings": "Сохранить настройки",
        "data_management": "Управление данными",
        "total_analyses": "Всего анализов в истории",
        "clear_history": "Очистить историю анализов",
        "history_cleared": "История очищена!",
        "settings_saved": "Настройки сохранены!",
        "you": "Вы",
        "analyst": "Аналитик",
        "analyzing": "Анализируем",
        "analyzing_text": "Анализируем текст...",
        "analyzing_reviews": "Анализируем отзывы...",
        "file_upload_error": "Ошибка при обработке файла",
        "unsupported_format": "Неподдерживаемый формат файла",
        "no_reviews": "Не удалось извлечь отзывы из файла",
        "no_data": "Нет данных для анализа. Сначала проанализируйте отзывы на главной странице."
    }
}


def apply_custom_css(theme):
    if theme == "dark":
        css = """
        <style>
        .main { background-color: #16251C; }
        .stApp { background-color: #16251C; }
        .nav-container {
            display: flex;
            justify-content: center;
            gap: 50px;
            padding: 20px 0;
            margin-bottom: 30px;
            border-bottom: 2px solid #3A6B3F;
        }
        .nav-btn {
            background: transparent;
            border: none;
            cursor: pointer;
            padding: 15px;
            border-radius: 10px;
            transition: all 0.3s ease;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 8px;
        }
        .nav-btn:hover {
            background-color: #2D4A35;
        }
        .nav-btn.active {
            background-color: #3A6B3F;
        }
        .nav-icon {
            font-size: 24px;
        }
        .nav-label {
            font-size: 14px;
            color: #A1D99A;
        }
        .nav-btn.active .nav-label {
            color: #E8F5E8;
        }
        .average-value {
            text-align: center;
            margin: 40px 0;
        }
        .average-number {
            font-size: 120px;
            font-weight: bold;
            color: #6ABD6A;
            line-height: 1;
            margin-bottom: 10px;
        }
        .average-label {
            font-size: 24px;
            color: #A1D99A;
        }
        .chat-container {
            background-color: #1F3B26;
            border-radius: 15px;
            padding: 20px;
            margin-top: 30px;
        }
        .chat-message {
            padding: 15px;
            margin: 10px 0;
            border-radius: 10px;
            max-width: 80%;
        }
        .user-message {
            background-color: #2D4A35;
            margin-left: auto;
            border: 1px solid #3A6B3F;
            color: #E8F5E8 !important;
        }
        .bot-message {
            background-color: #1F3B26;
            margin-right: auto;
            border: 1px solid #6ABD6A;
            color: #E8F5E8 !important;
        }
        .stTextInput>div>div>input {
            background-color: #0A1A10 !important;
            color: #E8F5E8 !important;
            border: 1px solid #3A6B3F !important;
        }
        .stButton>button { 
            background-color: #3A6B3F !important; 
            color: #E8F5E8 !important; 
            border: none !important;
            border-radius: 8px !important;
        }
        .stButton>button:hover { 
            background-color: #6ABD6A !important;
            color: #16251C !important;
        }
        .stFileUploader > div > div > button {
            background-color: #3A6B3F !important;
            color: #E8F5E8 !important;
            border: none !important;
            border-radius: 8px !important;
        }
        .stSelectbox>div>div>div {
            background-color: #0A1A10 !important;
            color: #E8F5E8 !important;
        }
        .stDataFrame {
            background-color: #1F3B26 !important;
            color: #E8F5E8 !important;
        }
        </style>
        """
    else:
        css = """
        <style>
        .main { background-color: #FFF8E1; }
        .stApp { background-color: #FFF8E1; }
        .nav-container {
            display: flex;
            justify-content: center;
            gap: 50px;
            padding: 20px 0;
            margin-bottom: 30px;
            border-bottom: 2px solid #FFE082;
        }
        .nav-btn {
            background: transparent;
            border: none;
            cursor: pointer;
            padding: 15px;
            border-radius: 10px;
            transition: all 0.3s ease;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 8px;
        }
        .nav-btn:hover {
            background-color: #FFE082;
        }
        .nav-btn.active {
            background-color: #FFEDAA;
        }
        .nav-icon {
            font-size: 24px;
        }
        .nav-label {
            font-size: 14px;
            color: #F4B400;
        }
        .nav-btn.active .nav-label {
            color: #333333;
        }
        .average-value {
            text-align: center;
            margin: 40px 0;
        }
        .average-number {
            font-size: 120px;
            font-weight: bold;
            color: #FFCD3C;
            line-height: 1;
            margin-bottom: 10px;
        }
        .average-label {
            font-size: 24px;
            color: #F4B400;
        }
        .chat-container {
            background-color: #FFEDAA;
            border-radius: 15px;
            padding: 20px;
            margin-top: 30px;
        }
        .chat-message {
            padding: 15px;
            margin: 10px 0;
            border-radius: 10px;
            max-width: 80%;
        }
        .user-message {
            background-color: #FFF8E1;
            margin-left: auto;
            border: 1px solid #FFE082;
            color: #333333 !important;
        }
        .bot-message {
            background-color: #FFEDAA;
            margin-right: auto;
            border: 1px solid #FFCD3C;
            color: #333333 !important;
        }
        .stTextInput>div>div>input {
            background-color: #FFEDAA !important;
            color: #333333 !important;
            border: 1px solid #FFE082 !important;
        }
        .stButton>button { 
            background-color: #FFCD3C !important; 
            color: #333333 !important; 
            border: none !important;
            border-radius: 8px !important;
        }
        .stButton>button:hover { 
            background-color: #FFE082 !important;
        }
        .stFileUploader > div > div > button {
            background-color: #FFCD3C !important;
            color: #333333 !important;
            border: none !important;
            border-radius: 8px !important;
        }
        .stSelectbox>div>div>div {
            background-color: #FFEDAA !important;
            color: #333333 !important;
        }
        .stDataFrame {
            background-color: #FFEDAA !important;
            color: #333333 !important;
        }
        </style>
        """
    st.markdown(css, unsafe_allow_html=True)


def render_navigation():
    texts = TEXTS[st.session_state.language]

    col1, col2, col3 = st.columns(3)

    with col1:
        btn_style = "primary" if st.session_state.current_page == "chat" else "secondary"
        if st.button("💬\nЧат", use_container_width=True, type=btn_style):
            st.session_state.current_page = "chat"
            st.rerun()

    with col2:
        btn_style = "primary" if st.session_state.current_page == "analytics" else "secondary"
        if st.button("📊\n" + texts['deep_analysis'], use_container_width=True, type=btn_style):
            st.session_state.current_page = "analytics"
            st.rerun()

    with col3:
        btn_style = "primary" if st.session_state.current_page == "settings" else "secondary"
        if st.button("⚙️\n" + texts['settings'], use_container_width=True, type=btn_style):
            st.session_state.current_page = "settings"
            st.rerun()


def analyze_sentiment(text_data, file_type, language):
    """Анализ тональности текста"""
    try:
        if st.session_state.model is None:
            st.error("❌ Модель не загружена")
            return None

        if isinstance(text_data, list):
            # Пакетный анализ
            return analyze_batch(text_data)
        else:
            # Анализ одного текста
            return analyze_single(text_data)

    except Exception as e:
        st.error(f"❌ Ошибка анализа: {str(e)}")
        return None


def analyze_single(text):
    """Анализ одного текста"""
    try:
        inputs = st.session_state.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = st.session_state.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)

        scores = predictions[0].tolist()
        sentiment_map = {0: "neutral", 1: "positive", 2: "negative"}
        sentiment_idx = scores.index(max(scores))

        result = {
            "review_text": text,
            "sentiment_score": round(scores[sentiment_idx], 3),
            "category": sentiment_map[sentiment_idx],
            "confidence": round(max(scores), 3)
        }

        return {
            "analysis_id": f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "timestamp": datetime.now().isoformat(),
            "total_reviews": 1,
            "results": [result],
            "summary": {
                "average_score": round(scores[sentiment_idx], 2),
                "median_score": round(scores[sentiment_idx], 2),
                "std_deviation": 0.0,
                "positive_count": 1 if sentiment_map[sentiment_idx] == "positive" else 0,
                "neutral_count": 1 if sentiment_map[sentiment_idx] == "neutral" else 0,
                "negative_count": 1 if sentiment_map[sentiment_idx] == "negative" else 0,
                "positive_percentage": 100.0 if sentiment_map[sentiment_idx] == "positive" else 0.0,
                "neutral_percentage": 100.0 if sentiment_map[sentiment_idx] == "neutral" else 0.0,
                "negative_percentage": 100.0 if sentiment_map[sentiment_idx] == "negative" else 0.0
            }
        }

    except Exception as e:
        st.error(f"❌ Ошибка анализа текста: {str(e)}")
        return None


def analyze_batch(texts):
    """Пакетный анализ текстов"""
    try:
        results = []

        progress_bar = st.progress(0)
        status_text = st.empty()

        for i, text in enumerate(texts):
            status_text.text(f"📊 Анализируем отзыв {i + 1} из {len(texts)}...")

            inputs = st.session_state.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )

            with torch.no_grad():
                outputs = st.session_state.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)

            scores = predictions[0].tolist()
            sentiment_map = {0: "neutral", 1: "positive", 2: "negative"}
            sentiment_idx = scores.index(max(scores))

            result = {
                "review_text": text,
                "sentiment_score": round(scores[sentiment_idx], 3),
                "category": sentiment_map[sentiment_idx],
                "confidence": round(max(scores), 3)
            }
            results.append(result)

            progress_bar.progress((i + 1) / len(texts))

        status_text.empty()

        # Статистика
        sentiment_counts = {
            "positive": len([r for r in results if r["category"] == "positive"]),
            "neutral": len([r for r in results if r["category"] == "neutral"]),
            "negative": len([r for r in results if r["category"] == "negative"])
        }

        total = len(results)
        sentiment_scores = [r["sentiment_score"] for r in results]

        return {
            "analysis_id": f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "timestamp": datetime.now().isoformat(),
            "total_reviews": total,
            "results": results,
            "summary": {
                "average_score": round(np.mean(sentiment_scores), 2) if sentiment_scores else 0,
                "median_score": round(np.median(sentiment_scores), 2) if sentiment_scores else 0,
                "std_deviation": round(np.std(sentiment_scores), 2) if sentiment_scores else 0,
                "positive_count": sentiment_counts["positive"],
                "neutral_count": sentiment_counts["neutral"],
                "negative_count": sentiment_counts["negative"],
                "positive_percentage": round(sentiment_counts["positive"] / total * 100, 1) if total > 0 else 0,
                "neutral_percentage": round(sentiment_counts["neutral"] / total * 100, 1) if total > 0 else 0,
                "negative_percentage": round(sentiment_counts["negative"] / total * 100, 1) if total > 0 else 0
            }
        }

    except Exception as e:
        st.error(f"❌ Ошибка пакетного анализа: {str(e)}")
        return None


def process_text_file(file):
    text = file.getvalue().decode("utf-8")
    reviews = [line.strip() for line in text.split('\n') if line.strip()]
    return reviews


def process_csv_file(file):
    df = pd.read_csv(file)
    reviews = df.iloc[:, 0].dropna().astype(str).tolist()
    return reviews


def process_json_file(file):
    data = json.load(file)
    if isinstance(data, list):
        reviews = [str(item) for item in data]
    else:
        reviews = [str(data.get('review', data.get('text', 'No review text')))]
    return reviews


def create_histogram(scores, theme):
    fig = go.Figure()
    colors = ['#6ABD6A', '#FFCD3C']
    color = colors[0] if theme == "dark" else colors[1]

    fig.add_trace(go.Histogram(
        x=scores,
        nbinsx=10,
        marker_color=color,
        opacity=0.7,
        name="Distribution of ratings"
    ))

    fig.update_layout(
        title="Гистограмма распределения оценок тональности",
        xaxis_title="Оценка тональности (0-2)",
        yaxis_title="Количество отзывов",
        bargap=0.1,
        template="plotly_dark" if theme == "dark" else "plotly_white"
    )
    return fig


def create_box_plot(scores, theme):
    colors = ['#3A6B3F', '#FFE082']
    color = colors[0] if theme == "dark" else colors[1]

    fig = go.Figure()
    fig.add_trace(go.Box(
        y=scores,
        name="Оценки тональности",
        marker_color=color,
        boxpoints='all'
    ))

    fig.update_layout(
        title="Box plot распределения оценок",
        yaxis_title="Оценка тональности",
        template="plotly_dark" if theme == "dark" else "plotly_white"
    )
    return fig


def create_sentiment_pie(summary, theme):
    labels = ['Позитивные', 'Нейтральные', 'Негативные']
    values = [summary['positive_count'], summary['neutral_count'], summary['negative_count']]

    colors_pie = ['#6ABD6A', '#FFCD3C', '#FF6B6B'] if theme == "dark" else ['#A1D99A', '#FFE082', '#FFA726']

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        marker_colors=colors_pie
    )])

    fig.update_layout(
        title="Распределение отзывов по категориям"
    )
    return fig


def chat_page():
    texts = TEXTS[st.session_state.language]

    # Отображение средней оценки
    if st.session_state.history:
        last_analysis = st.session_state.history[-1]
        summary = last_analysis['summary']

        st.markdown(f"""
        <div class="average-value">
            <div class="average-number">{summary['average_score']}</div>
            <div class="average-label">{texts['average_sentiment']}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="average-value">
            <div class="average-number">-</div>
            <div class="average-label">{texts['upload_file']}</div>
        </div>
        """, unsafe_allow_html=True)

    # Контейнер чата
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)

    # История сообщений
    chat_history = st.container(height=400)
    with chat_history:
        if not st.session_state.chat_messages:
            st.markdown(f"""
            <div style='text-align: center; padding: 40px; color: #666;'>
                <h3>🤖 {texts['welcome']}</h3>
                <p>{texts['welcome_message']}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in st.session_state.chat_messages:
                if msg["type"] == "user":
                    st.markdown(f"""
                    <div class="chat-message user-message">
                        <strong>{texts['you']}:</strong><br>
                        {msg['content']}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="chat-message bot-message">
                        <strong>🤖 {texts['analyst']}:</strong><br>
                        {msg['content']}
                    </div>
                    """, unsafe_allow_html=True)

    # Панель ввода
    col1, col2 = st.columns([4, 1])

    with col1:
        user_input = st.text_input(
            texts['enter_message'],
            label_visibility="collapsed",
            placeholder=texts['enter_review'],
            key="user_input"
        )

    with col2:
        analyze_text = st.button(texts['send'], use_container_width=True, key="send_button")

    # Загрузка файлов
    st.markdown(f"**{texts['upload_file_btn']}**")
    uploaded_file = st.file_uploader(
        texts['file_formats'],
        type=['txt', 'csv', 'json'],
        label_visibility="collapsed",
        key="file_uploader"
    )

    st.markdown('</div>', unsafe_allow_html=True)

    # Обработка текстового ввода
    if analyze_text and user_input:
        with st.spinner(texts['analyzing_text']):
            analysis = analyze_sentiment(user_input, "text", st.session_state.language)

        if analysis:
            st.session_state.history.append(analysis)
            st.session_state.chat_messages.append({
                "type": "user",
                "content": user_input
            })
            st.session_state.chat_messages.append({
                "type": "assistant",
                "content": f"✅ {texts['analysis_complete']} {texts['sentiment']}: {analysis['results'][0]['category']} ({texts['score']}: {analysis['results'][0]['sentiment_score']}/2)"
            })
            st.rerun()

    # Обработка загруженного файла
    if uploaded_file is not None and uploaded_file.name not in st.session_state.processed_files:
        try:
            file_type = uploaded_file.name.split('.')[-1].lower()

            if file_type == 'txt':
                reviews = process_text_file(uploaded_file)
            elif file_type == 'csv':
                reviews = process_csv_file(uploaded_file)
            elif file_type == 'json':
                reviews = process_json_file(uploaded_file)
            else:
                st.error(texts['unsupported_format'])
                return

            if reviews:
                st.session_state.processed_files.add(uploaded_file.name)

                with st.spinner(texts['analyzing_reviews']):
                    analysis = analyze_sentiment(reviews, file_type, st.session_state.language)

                if analysis:
                    st.session_state.history.append(analysis)
                    st.session_state.chat_messages.append({
                        "type": "user",
                        "content": f"📎 {uploaded_file.name} ({len(reviews)} reviews)"
                    })
                    st.session_state.chat_messages.append({
                        "type": "assistant",
                        "content": f"✅ {texts['file_processed']}<br>• {analysis['summary']['positive_percentage']}% {texts['positive']}<br>• {analysis['summary']['neutral_percentage']}% {texts['neutral']}<br>• {analysis['summary']['negative_percentage']}% {texts['negative']}<br>{texts['average_score']}: {analysis['summary']['average_score']}/2"
                    })
                    st.rerun()
            else:
                st.warning(texts['no_reviews'])

        except Exception as e:
            st.error(f"{texts['file_upload_error']}: {str(e)}")


def analytics_page():
    texts = TEXTS[st.session_state.language]

    st.markdown(f"<h1 style='text-align: center; margin-bottom: 30px;'>📈 {texts['deep_analysis']}</h1>",
                unsafe_allow_html=True)

    if not st.session_state.history:
        st.info(texts['no_data'])
        return

    analysis_options = [f"{hist['analysis_id']} ({hist['total_reviews']} {texts['total_reviews'].lower()})"
                        for hist in st.session_state.history]
    selected_analysis = st.selectbox(texts['select_analysis'], analysis_options)

    if selected_analysis:
        analysis_index = analysis_options.index(selected_analysis)
        current_analysis = st.session_state.history[analysis_index]
        scores = [result["sentiment_score"] for result in current_analysis["results"]]
        summary = current_analysis["summary"]

        # Ключевые метрики
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(texts['average_score'], f"{summary['average_score']}/2")
        with col2:
            st.metric(texts['median'], f"{summary['median_score']}/2")
        with col3:
            st.metric(texts['std_dev'], f"{summary['std_deviation']}")
        with col4:
            st.metric(texts['total_reviews'], current_analysis['total_reviews'])

        # Визуализации
        col_viz1, col_viz2 = st.columns(2)

        with col_viz1:
            st.plotly_chart(create_histogram(scores, st.session_state.theme), use_container_width=True)

        with col_viz2:
            st.plotly_chart(create_box_plot(scores, st.session_state.theme), use_container_width=True)

        # Круговая диаграмма
        st.plotly_chart(create_sentiment_pie(summary, st.session_state.theme), use_container_width=True)

        # Детальная таблица результатов
        st.subheader(texts['detailed_results'])
        results_df = pd.DataFrame(current_analysis["results"])
        st.dataframe(results_df, use_container_width=True)


def settings_page():
    texts = TEXTS[st.session_state.language]

    st.markdown(f"<h1 style='text-align: center; margin-bottom: 30px;'>⚙️ {texts['settings']}</h1>",
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader(texts['appearance'])
        theme = st.selectbox(texts['theme'], ["light", "dark"],
                             index=0 if st.session_state.theme == "light" else 1)

        language_options = [texts['russian'], texts['english'], texts['japanese']]
        language_values = ["ru", "en", "ja"]

        current_lang_index = language_values.index(st.session_state.language)
        language = st.radio(texts['language'], language_options, index=current_lang_index)

        if st.button(texts['save_settings'], use_container_width=True):
            st.session_state.theme = theme
            lang_index = language_options.index(language)
            st.session_state.language = language_values[lang_index]
            st.success(texts['settings_saved'])
            st.rerun()

    with col2:
        st.subheader(texts['data_management'])
        st.info(f"{texts['total_analyses']}: {len(st.session_state.history)}")

        if st.button(texts['clear_history'], type="secondary", use_container_width=True):
            st.session_state.history = []
            st.session_state.chat_messages = []
            st.session_state.processed_files = set()
            st.success(texts['history_cleared'])
            st.rerun()


def main():
    st.set_page_config(
        page_title="Sentiment Analyzer",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="collapsed"
    )

    # Проверка загрузки модели
    if st.session_state.model is None:
        st.warning("🔄 Модель загружается... Подождите немного")
        st.session_state.model, st.session_state.tokenizer = load_model()

    init_session_state()
    apply_custom_css(st.session_state.theme)
    render_navigation()

    if st.session_state.current_page == "chat":
        chat_page()
    elif st.session_state.current_page == "analytics":
        analytics_page()
    elif st.session_state.current_page == "settings":
        settings_page()


if __name__ == "__main__":
    main()