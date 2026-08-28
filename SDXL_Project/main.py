import math
import os
import random
import re
import sys
import threading
import time
import urllib.request
import warnings
from datetime import datetime
from typing import Dict

os.environ.setdefault("HF_HOME", r"E:\Project AR\models\huggingface")

import torch
from diffusers import StableDiffusionXLPipeline
from PyQt6.QtCore import QObject, QThread, Qt, QStringListModel, pyqtSignal, QPoint, QEvent, QTimer, QUrl
from PyQt6.QtGui import QPixmap, QPainter, QColor, QPen, QBrush, QLinearGradient, QFont
from PyQt6.QtWidgets import (
	QApplication,
	QComboBox,
	QCompleter,
	QFileDialog,
	QFormLayout,
	QFrame,
	QHBoxLayout,
	QInputDialog,
	QLabel,
	QLineEdit,
	QMainWindow,
	QMessageBox,
	QProgressBar,
	QPushButton,
	QScrollArea,
	QSlider,
	QSizePolicy,
	QVBoxLayout,
	QWidget,
)
try:
	from wordfreq import top_n_list
except ImportError:
	top_n_list = None
try:
	from deep_translator import GoogleTranslator
except ImportError:
	GoogleTranslator = None

_pipeline = None
_pipeline_device = None


class GenerationCancelled(Exception):
	pass

TRANSLATIONS = {
	"замок": "castle", "скала": "cliff", "скале": "cliff", "лес": "forest", "лесом": "forest", "туман": "fog", "туманным": "foggy",
	"на": "on", "над": "above", "под": "under", "с": "with", "и": "and",
	"в": "in", "у": "near", "из": "from", "около": "near", "находится": "is located",
	"горный": "mountain", "горном": "mountain", "пейзаж": "landscape", "футуристический": "futuristic",
	"город": "city", "дом": "house", "комната": "room", "портрет": "portrait",
	"корабль": "ship", "корабля": "ship", "кораблем": "ship", "терпит крушение": "is sinking in a shipwreck",
	"крушение": "shipwreck", "тонет": "is sinking", "океанский": "ocean",
	"лицо": "face", "женщина": "woman", "мужчина": "man", "девушка": "girl",
	"парень": "young man", "ребенок": "child", "кот": "cat", "собака": "dog",
	"дракон": "dragon", "робот": "robot", "космос": "space", "планета": "planet",
	"гора": "mountain", "море": "sea", "океан": "ocean", "озеро": "lake",
	"река": "river", "цветы": "flowers", "дерево": "tree", "ночь": "night",
	"день": "day", "утро": "morning", "вечер": "evening", "снег": "snow",
	"дождь": "rain", "солнечный": "sunny", "красивый": "beautiful", "реалистичный": "realistic",
	"фотореализм": "photorealism", "масляная": "oil", "живопись": "painting", "киберпанк": "cyberpunk",
	"акварель": "watercolor", "рендер": "render", "спокойное": "calm", "таинственное": "mysterious",
	"радостное": "joyful", "эпическое": "epic", "меланхоличное": "melancholic", "мягкий": "soft",
	"утренний": "morning", "свет": "light", "неоновое": "neon", "золотой": "golden",
	"час": "hour", "драматичный": "dramatic", "контраст": "contrast", "студийный": "studio",
	"крупный": "close-up", "широкий": "wide", "кинематографичный": "cinematic", "кадр": "shot",
	"вид": "view", "сверху": "from above", "симметричная": "symmetrical", "правило": "rule",
	"третей": "thirds", "цветовая": "color", "палитра": "palette", "теплые": "warm",
	"тона": "tones", "холодные": "cool", "пастельная": "pastel", "черно-белая": "black and white",
	"насыщенная": "vibrant", "приглушенные": "muted", "естественная": "natural", "яркие": "bright",
	"очень": "very", "стилизованное": "stylized", "умеренная": "moderate", "максимально": "maximum",
	"физически": "physically", "корректный": "correct", "цвета": "colors",
}

FEATURE_TRANSLATIONS = {
	"фотореализм": "photorealistic",
	"масляная живопись": "oil painting",
	"киберпанк": "cyberpunk",
	"акварель": "watercolor",
	"3D-рендер": "3D render",
	"спокойное": "calm mood",
	"таинственное": "mysterious mood",
	"радостное": "joyful mood",
	"эпическое": "epic mood",
	"меланхоличное": "melancholic mood",
	"мягкий утренний свет": "soft morning light",
	"неоновое освещение": "neon lighting",
	"золотой час": "golden hour lighting",
	"драматичный контраст": "dramatic high-contrast lighting",
	"студийный свет": "studio lighting",
	"крупный план": "close-up composition",
	"широкий кинематографичный кадр": "wide cinematic shot",
	"вид сверху": "top-down view",
	"симметричная композиция": "symmetrical composition",
	"правило третей": "rule of thirds composition",
	"теплые тона": "warm color palette",
	"холодные тона": "cool color palette",
	"пастельная": "pastel color palette",
	"черно-белая": "black and white color palette",
	"насыщенная": "vibrant color palette",
	"приглушенные цвета": "muted colors",
	"естественная насыщенность": "natural color saturation",
	"яркие насыщенные цвета": "bright saturated colors",
	"очень насыщенные цвета": "highly saturated colors",
	"стилизованное изображение": "stylized image",
	"умеренная реалистичность": "moderately realistic",
	"фотореалистично": "photorealistic",
	"максимально реалистично, физически корректный свет": "maximum realism, physically accurate lighting",
}

FANTASY_BANNER_URL = (
	"https://images.unsplash.com/photo-1511497584788-876760111969"
	"?auto=format&fit=crop&w=1400&q=80"
)

_common_russian_words = (
	[word for word in top_n_list("ru", 50000) if re.fullmatch(r"[а-яё]+", word.lower())]
	if top_n_list
	else []
)
_extra_subject_words = {
	"корабль", "лодка", "парусник", "самолет", "вертолет", "поезд", "автомобиль", "мотоцикл",
	"велосипед", "мост", "башня", "дворец", "храм", "крепость", "маяк", "порт", "деревня",
	"улица", "площадь", "сад", "парк", "поле", "луг", "пустыня", "джунгли", "берег", "остров",
	"водопад", "пещера", "вулкан", "облако", "молния", "радуга", "волна", "шторм", "буря", "ветер",
	"солнце", "луна", "звезды", "галактика", "туманность", "северное сияние", "огонь", "дым", "лед",
	"рыцарь", "воин", "король", "принцесса", "волшебник", "ведьма", "эльф", "гном", "русалка", "пираты",
	"тигр", "лев", "волк", "лиса", "медведь", "лошадь", "олень", "орел", "ворон", "бабочка",
	"роза", "тюльпан", "подсолнух", "гриб", "пальма", "ветка", "лист", "камень", "кристалл", "меч",
	"щит", "корона", "маска", "фонарь", "свеча", "книга", "карта", "сундук", "телескоп", "скульптура",
	"идет", "бежит", "летит", "плывет", "падает", "взрывается", "сражается", "исследует", "стоит", "сидит",
	"смотрит", "улыбается", "танцует", "спит", "летящий", "горящий", "разрушенный", "заброшенный", "древний", "огромный",
	"маленький", "красный", "оранжевый", "желтый", "зеленый", "синий", "фиолетовый", "розовый", "белый", "черный",
}
SUBJECT_WORD_SUGGESTIONS = sorted(
	{
		*TRANSLATIONS.keys(),
		*_common_russian_words,
		*_extra_subject_words,
		"смотрит",
		"летит",
		"стоит",
		"плывет",
		"крупным",
		"планом",
		"ночью",
		"днем",
		"утром",
		"вечером",
		"светом",
		"высокими",
		"башнями",
		"скользит",
		"красный",
		"синий",
		"зеленый",
		"желтый",
		"черный",
		"белый",
		"пышный",
		"драматичный",
		"реалистичный",
		"естественный",
		"светлый",
		"темный",
		"неоновый",
		"золотой",
		"мягкий",
		"теплый",
		"холодный",
		"мрачный",
		"яркий",
		"загадочный",
	},
	key=lambda word: (-len(word), word),
)


def translate_subject(text: str) -> str:
	translated = text.lower()
	for source, target in sorted(TRANSLATIONS.items(), key=lambda item: -len(item[0])):
		pattern = rf"(?<!\w){re.escape(source)}(?!\w)"
		translated = re.sub(pattern, target, translated)
	return translated


_translation_cache: dict[str, str] = {}


def translate_prompt_text(text: str) -> str:
	cache_key = text.strip().lower()
	if not cache_key:
		return ""
	if cache_key in _translation_cache:
		return _translation_cache[cache_key]

	translated = ""
	if GoogleTranslator is not None:
		try:
			translated = GoogleTranslator(source="auto", target="en").translate(text.strip()) or ""
		except Exception:
			translated = ""
		if translated.lower().startswith(("error ", "exception ")):
			translated = ""
	if not translated:
		translated = translate_subject(text)
	_translation_cache[cache_key] = translated
	return translated


class ImageWorker(QObject):
	finished = pyqtSignal(bytes, float)
	failed = pyqtSignal(str)
	cancelled = pyqtSignal()
	progress = pyqtSignal(int, str)

	def __init__(self, prompt: str, size: str, steps: int) -> None:
		super().__init__()
		self.prompt = prompt
		self.size = size
		self.steps = steps
		self.started_at = time.monotonic()
		self.cancel_event = threading.Event()

	def request_stop(self) -> None:
		self.cancel_event.set()

	def _raise_if_cancelled(self) -> None:
		if self.cancel_event.is_set():
			raise GenerationCancelled()

	@staticmethod
	def format_duration(seconds: float) -> str:
		minutes, seconds = divmod(max(0, int(seconds)), 60)
		hours, minutes = divmod(minutes, 60)
		if hours:
			return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
		return f"{minutes:02d}:{seconds:02d}"

	def run(self) -> None:
		try:
			self.started_at = time.monotonic()
			self._raise_if_cancelled()
			device = "cuda" if torch.cuda.is_available() else "cpu"
			dtype = torch.float16 if device == "cuda" else torch.float32
			global _pipeline, _pipeline_device
			self.progress.emit(5, "Загрузка модели")
			if device == "cuda":
				torch.backends.cuda.matmul.allow_tf32 = True
			if _pipeline is None or _pipeline_device != device:
				with warnings.catch_warnings():
					warnings.filterwarnings("ignore", message="`torch_dtype` is deprecated")
					_pipeline = StableDiffusionXLPipeline.from_pretrained(
						"stabilityai/stable-diffusion-xl-base-1.0",
						torch_dtype=dtype,
						use_safetensors=True,
					)
				_pipeline.to(device)
				_pipeline_device = device
			pipeline = _pipeline

			def update_progress(_pipeline, step, _timestep, callback_kwargs):
				self._raise_if_cancelled()
				percent = 10 + int((step + 1) / self.steps * 85)
				elapsed = time.monotonic() - self.started_at
				average_step = elapsed / (step + 1)
				remaining = average_step * (self.steps - step - 1)
				message = (
					f"Генерация: шаг {step + 1}/{self.steps} | "
					f"прошло {self.format_duration(elapsed)} | "
					f"осталось ~{self.format_duration(remaining)}"
				)
				self.progress.emit(percent, message)
				return callback_kwargs

			self._raise_if_cancelled()
			self.progress.emit(10, f"Подготовка ({device.upper()})")
			seed = random.SystemRandom().randrange(0, 2**32)
			generator = torch.Generator(device=device).manual_seed(seed)
			image = pipeline(
				prompt=self.prompt,
				prompt_2=self.prompt,
				negative_prompt=(
					"text, letters, words, watermark, logo, blurry, low quality, "
					"distorted, deformed, duplicate, cropped, bad anatomy, "
					"asymmetrical eyes, crossed eyes, malformed eyes, deformed face, "
					"extra teeth, fused fingers, plastic skin, uncanny face"
				),
				negative_prompt_2=(
					"text, letters, words, watermark, logo, blurry, low quality, distorted, "
					"deformed, duplicate, cropped, bad anatomy, deformed face"
				),
				num_inference_steps=self.steps,
				guidance_scale=8.0 if self.steps <= 20 else 7.0,
				guidance_rescale=0.0 if self.steps <= 20 else 0.7,
				generator=generator,
				width=int(self.size.split("x")[0]),
				height=int(self.size.split("x")[1]),
				callback_on_step_end=update_progress,
			).images[0]
			self._raise_if_cancelled()
			self.progress.emit(98, "Сохранение изображения")
			from io import BytesIO
			buffer = BytesIO()
			image.save(buffer, format="PNG")
			self.finished.emit(buffer.getvalue(), time.monotonic() - self.started_at)
		except GenerationCancelled:
			self.cancelled.emit()
		except Exception as error:
			self.failed.emit(str(error))


class AnimatedBackdrop(QWidget):
	def __init__(self, parent=None) -> None:
		super().__init__(parent)
		self.phase = 0
		self.timer = QTimer(self)
		self.timer.timeout.connect(self._animate)
		self.timer.start(40)
		self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

	def _animate(self) -> None:
		self.phase += 1
		self.update()

	def paintEvent(self, event) -> None:
		painter = QPainter(self)
		painter.setRenderHint(QPainter.RenderHint.Antialiasing)
		rect = self.rect()
		bg = QLinearGradient(0, 0, rect.width(), rect.height())
		bg.setColorAt(0.0, QColor(12, 15, 21, 255))
		bg.setColorAt(0.38, QColor(25, 18, 31, 255))
		bg.setColorAt(1.0, QColor(9, 18, 23, 255))
		painter.fillRect(rect, bg)

		for i in range(6):
			cx = rect.width() * (0.18 + i * 0.14) + math.sin((self.phase + i * 18) * 0.06) * 60
			cy = rect.height() * (0.25 + (i % 3) * 0.22) + math.cos((self.phase + i * 11) * 0.07) * 40
			radius = 140 + i * 25
			glow = QColor(214, 171, 97, 24 + i * 8)
			painter.setPen(QPen(glow, 1))
			painter.setBrush(QColor(214, 171, 97, 8))
			painter.drawEllipse(int(cx - radius), int(cy - radius), int(radius * 2), int(radius * 2))

		for i in range(8):
			x = (i * 190 + self.phase * 2) % (rect.width() + 180) - 90
			y = 40 + (i % 4) * 180 + math.sin((self.phase + i) * 0.10) * 24
			painter.setPen(QPen(QColor(255, 217, 142, 80), 2))
			painter.drawArc(int(x), int(y), 80, 80, 0, 360 * 16)
			painter.drawLine(int(x + 40), int(y + 40), int(x + 70), int(y + 70))
			painter.drawLine(int(x + 40), int(y + 40), int(x + 10), int(y + 70))
			painter.drawLine(int(x + 40), int(y + 40), int(x + 70), int(y + 10))

		painter.setPen(QPen(QColor(212, 168, 93, 90), 1))
		for i in range(0, rect.width(), 140):
			painter.drawLine(i, 0, i + 30, rect.height())
		for i in range(0, rect.height(), 140):
			painter.drawLine(0, i, rect.width(), i + 30)

		super().paintEvent(event)


class FantasyImageBackdrop(AnimatedBackdrop):
	def __init__(self, parent=None) -> None:
		super().__init__(parent)
		self.image_widget = QLabel(self)
		self.image_widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
		self.image_widget.setScaledContents(True)
		self.image_widget.setStyleSheet("background: #080b10;")
		self.image_widget.lower()
		self.overlay = QWidget(self)
		self.overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
		self.overlay.setStyleSheet("background: rgba(5, 8, 13, 150);")
		self.overlay.lower()
		self.image_paths = self._find_images()
		self.image_index = -1
		self.image_timer = QTimer(self)
		self.image_timer.timeout.connect(self._show_next_image)
		if self.image_paths:
			self._show_next_image()
			self.image_timer.start(10000)
		else:
			self.image_widget.hide()
			self.overlay.hide()

	def _find_images(self) -> list[str]:
		image_dir = os.path.join(os.path.dirname(__file__), "fantasy_images")
		os.makedirs(image_dir, exist_ok=True)
		paths = [
			os.path.join(image_dir, name)
			for name in os.listdir(image_dir)
			if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
		]
		random.shuffle(paths)
		return paths

	def _show_next_image(self) -> None:
		if not self.image_paths:
			return
		self.image_index = (self.image_index + 1) % len(self.image_paths)
		if len(self.image_paths) > 1 and self.image_index == 0:
			random.shuffle(self.image_paths)
		pixmap = QPixmap(self.image_paths[self.image_index])
		if not pixmap.isNull():
			self.image_widget.setPixmap(pixmap)

	def resizeEvent(self, event) -> None:
		self.image_widget.setGeometry(self.rect())
		self.overlay.setGeometry(self.rect())
		super().resizeEvent(event)


class ImageGeneratorWindow(QMainWindow):
	def __init__(self) -> None:
		super().__init__()
		self.thread: QThread | None = None
		self.worker: ImageWorker | None = None
		self.original_pixmap = QPixmap()
		self.zoom_factor = 1.0
		self.preview_offset = QPoint(0, 0)
		self.preview_dragging = False
		self.preview_drag_start = QPoint()
		self.preview_drag_origin = QPoint()
		self.setWindowTitle("Генератор изображений")
		screen = QApplication.primaryScreen()
		available = screen.availableGeometry() if screen else None
		minimum_width = max(1050, available.width() // 2) if available else 1050
		minimum_height = max(820, available.height() // 2) if available else 820
		self.setMinimumSize(minimum_width, minimum_height)
		self.resize(1150, 840)
		self._build_ui()

	def resizeEvent(self, event) -> None:
		super().resizeEvent(event)
		self._update_ui_scale()
		if not self.original_pixmap.isNull():
			self.update_zoom()

	def _update_ui_scale(self) -> None:
		if not hasattr(self, "subject_input"):
			return
		scale = max(0.78, min(1.18, min(self.width() / 1050, self.height() / 720)))
		font_size = max(8, round(11 * scale))
		field_height = max(28, round(32 * scale))
		for widget_type in (QLineEdit, QComboBox, QPushButton, QProgressBar):
			for widget in self.findChildren(widget_type):
				font = QFont(widget.font())
				font.setPointSize(font_size)
				widget.setFont(font)
				widget.setMinimumHeight(field_height)
		for widget in self.findChildren(QLabel):
			font = QFont(widget.font())
			font.setPointSize(max(8, round(11 * scale)))
			widget.setFont(font)
		banner_font = QFont(self.banner.font())
		banner_font.setPointSize(max(11, round(16 * scale)))
		self.banner.setFont(banner_font)
		self.banner.setMinimumHeight(max(78, round(110 * scale)))

	def _build_ui(self) -> None:
		central = AnimatedBackdrop()
		root_layout = QHBoxLayout(central)
		root_layout.setContentsMargins(18, 18, 18, 18)
		root_layout.setSpacing(16)

		left_panel = QWidget()
		left_layout = QVBoxLayout(left_panel)
		left_layout.setContentsMargins(0, 0, 0, 0)
		left_layout.setSpacing(8)
		left_panel.setMinimumWidth(260)
		left_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
		form = QFormLayout()
		form.setSpacing(7)
		form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

		self.banner = QLabel("Arcane Image Forge")
		self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
		self.banner.setMinimumHeight(110)
		self.banner.setStyleSheet(
			"background: rgba(12, 18, 25, 0.75); "
			"border: 1px solid #d8af62; "
			"border-radius: 18px; "
			"padding: 10px; "
			"color: #f7e7b1; "
			"font-weight: 700; "
			"letter-spacing: 1.5px;"
		)
		self.banner.setWordWrap(True)
		self._apply_fantasy_banner()
		left_layout.addWidget(self.banner)

		self.subject_input = QLineEdit()
		self.subject_input.setPlaceholderText("Введите отдельные слова: замок скала туман")
		self._suppress_subject_completion = False
		suggestions = [
			"замок",
			"скала",
			"лес",
			"туман",
			"город",
			"дракон",
			"женщина",
			"мужчина",
		]
		completer = QCompleter(suggestions, self)
		completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
		completer.setFilterMode(Qt.MatchFlag.MatchContains)
		self.subject_input.setCompleter(completer)
		self.subject_completer = completer
		self.subject_suggestions = QStringListModel(self)
		completer.setModel(self.subject_suggestions)
		completer.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
		completer.setMaxVisibleItems(8)
		completer.activated.connect(self.insert_subject_suggestion)
		self.subject_input.textChanged.connect(self.update_subject_suggestions)
		form.addRow("Объект / сюжет:", self.subject_input)
		self.add_capybara_button = QPushButton("Добавить капибару")
		self.add_capybara_button.setEnabled(False)
		self.add_capybara_button.clicked.connect(self.add_capybara)
		form.addRow("Прозрачный объект:", self.add_capybara_button)

		self.fields: Dict[str, QComboBox] = {}
		options = {
			"Художественный стиль": ["фотореализм", "масляная живопись", "киберпанк", "акварель", "3D-рендер"],
			"Настроение": ["спокойное", "таинственное", "радостное", "эпическое", "меланхоличное"],
			"Освещение": ["мягкий утренний свет", "неоновое освещение", "золотой час", "драматичный контраст", "студийный свет"],
			"Композиция": ["крупный план", "широкий кинематографичный кадр", "вид сверху", "симметричная композиция", "правило третей"],
			"Цветовая палитра": ["теплые тона", "холодные тона", "пастельная", "черно-белая", "насыщенная"],
			"Насыщенность": ["приглушенные цвета", "естественная насыщенность", "яркие насыщенные цвета", "очень насыщенные цвета"],
			"Реалистичность": ["стилизованное изображение", "умеренная реалистичность", "фотореалистично", "максимально реалистично, физически корректный свет"],
			"Соотношение сторон": [("Квадрат", "1024x1024"), ("Пейзаж", "1536x1024"), ("Портрет", "1024x1536")],
			"Качество": [("Черновик", 20), ("Стандарт", 30), ("Высокое", 40)],
		}
		for label, values in options.items():
			combo = QComboBox()
			for value in values:
				if isinstance(value, tuple):
					combo.addItem(value[0], value[1])
				else:
					combo.addItem(value)
			self.fields[label] = combo
			form.addRow(f"{label}:", combo)

		self.generate_button = QPushButton("Сгенерировать изображение")
		self.generate_button.clicked.connect(self.generate_image)
		self.stop_button = QPushButton("Остановить генерацию")
		self.stop_button.setEnabled(False)
		self.stop_button.clicked.connect(self.stop_generation)
		self.status = QLabel("Готово к генерации")
		self.status.setWordWrap(True)
		self.progress_bar = QProgressBar()
		self.progress_bar.setRange(0, 100)
		self.progress_bar.setValue(0)
		self.download_button = QPushButton("Скачать изображение")
		self.download_button.setEnabled(False)
		self.download_button.clicked.connect(self.download_image)
		self.reset_zoom_button = QPushButton("Сбросить масштаб")
		self.reset_zoom_button.clicked.connect(self.reset_zoom)
		self.preview_title = QLabel("Примеры")
		self.preview_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
		self.preview_title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
		self.preview_title.setMinimumHeight(32)
		self.preview_title.setStyleSheet(
			"background: transparent; "
			"color: #f9f0cf; "
			"font-weight: 700; "
			"letter-spacing: 1.2px;"
		)
		self.preview = QLabel()
		self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
		self.preview.setMargin(0)
		self.preview.setMinimumSize(0, 0)
		self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
		self.preview.setStyleSheet(
			"background: transparent; "
		)
		self.preview.setMouseTracking(True)
		self.preview.setCursor(Qt.CursorShape.OpenHandCursor)
		self.preview.installEventFilter(self)

		self.preview_scroll = QScrollArea()
		self.preview_scroll.setWidgetResizable(True)
		self.preview_scroll.setFrameShape(QFrame.Shape.NoFrame)
		self.preview_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
		self.preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
		self.preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
		self.preview_scroll.setWidget(self.preview)
		self.preview_scroll.viewport().setStyleSheet("background: transparent;")
		left_layout.addLayout(form)
		left_layout.addWidget(self.generate_button)
		left_layout.addWidget(self.stop_button)
		left_layout.addWidget(self.status)
		left_layout.addWidget(self.progress_bar)
		controls = QHBoxLayout()
		controls.addStretch()
		controls.addWidget(self.reset_zoom_button)
		controls.addWidget(self.download_button)
		left_layout.addLayout(controls)
		self.report = QLabel("Отчет появится после генерации")
		self.report.setWordWrap(True)
		left_layout.addWidget(self.report)

		right_panel = FantasyImageBackdrop()
		self.video_backdrop = right_panel
		right_layout = QVBoxLayout(right_panel)
		right_layout.setContentsMargins(12, 12, 12, 12)
		right_layout.setSpacing(4)
		right_layout.addWidget(self.preview_title)
		right_layout.addWidget(self.preview_scroll, 1)

		root_layout.addWidget(left_panel, 1)
		root_layout.addWidget(right_panel, 2)
		self.setCentralWidget(central)
		self.apply_fantasy_theme()
		left_panel.raise_()
		right_panel.raise_()
		self.preview_scroll.raise_()
		self.preview_title.raise_()
		self._update_ui_scale()

	def _create_fantasy_background(self) -> str:
		background_path = os.path.join(os.path.dirname(__file__), "fantasy_window_bg.png")
		pixmap = QPixmap(1600, 1200)
		pixmap.fill(Qt.GlobalColor.transparent)
		painter = QPainter(pixmap)
		painter.setRenderHint(QPainter.RenderHint.Antialiasing)
		gradient = QLinearGradient(0, 0, 1600, 1200)
		gradient.setColorAt(0.0, QColor("#0e1018"))
		gradient.setColorAt(0.45, QColor("#1a1b2a"))
		gradient.setColorAt(1.0, QColor("#0a171d"))
		painter.fillRect(pixmap.rect(), QBrush(gradient))

		for x in range(80, 1600, 240):
			for y in range(70, 1200, 260):
				painter.setPen(QPen(QColor("#d9af63"), 1.5))
				painter.drawEllipse(x, y, 110, 110)
				painter.drawLine(x + 55, y + 55, x + 90, y + 90)
				painter.drawLine(x + 55, y + 55, x + 20, y + 90)
				painter.drawLine(x + 55, y + 55, x + 90, y + 20)
				painter.drawLine(x + 55, y + 55, x + 20, y + 20)

		painter.setPen(QPen(QColor("#f0d79b"), 2))
		for i in range(10):
			x = 40 + i * 150
			painter.drawArc(x, 30, 120, 120, 0, 360 * 16)
			painter.drawArc(1400 - x, 1050, 120, 120, 0, 360 * 16)
		for x in range(100, 1500, 220):
			for y in range(120, 1080, 260):
				painter.drawRect(x, y, 60, 60)
				painter.drawLine(x, y, x + 60, y + 60)
				painter.drawLine(x + 60, y, x, y + 60)
		painter.end()
		pixmap.save(background_path)
		return background_path

	def _apply_fantasy_banner(self) -> None:
		try:
			with urllib.request.urlopen(FANTASY_BANNER_URL, timeout=15) as response:
				image_data = response.read()
			pixmap = QPixmap()
			if pixmap.loadFromData(image_data):
				pixmap = pixmap.scaled(1200, 180, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
				self.banner.setPixmap(pixmap)
				self.banner.setStyleSheet(
					"border: 1px solid #d8af62; "
					"border-radius: 18px; "
					"padding: 0; "
					"background: #0d1117;"
				)
				self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
				return
		except Exception:
			pass
		self.banner.setText("Arcane Image Forge")

	def apply_fantasy_theme(self) -> None:
		background_path = self._create_fantasy_background()
		self.setStyleSheet(
			"QMainWindow {"
			" background-image: url('" + background_path.replace('\\', '/') + "');"
			" background-position: center;"
			" background-repeat: no-repeat;"
			" background-attachment: fixed;"
			"}"
			"QWidget { color: #f5e9c7; }"
			"QLabel { color: #f5e9c7; }"
			"QLineEdit, QComboBox, QProgressBar, QTextEdit {"
			" background: rgba(15, 21, 26, 0.82);"
			" border: 1px solid #d4a85d;"
			" border-radius: 12px;"
			" color: #fff9ea;"
			" selection-background-color: #8d5a2d;"
			" padding: 8px 12px;"
			"}"
			"QComboBox::drop-down { border: none; }"
			"QComboBox QAbstractItemView {"
			" background: #17141d;"
			" color: #fff9db;"
			" selection-background-color: #8d5a2d;"
			" selection-color: #fffef7;"
			" border: 1px solid #d8af62;"
			" outline: none;"
			"}"
			"QComboBox QAbstractItemView::item {"
			" padding: 10px 12px;"
			" color: #fff9db;"
			" background: #17141d;"
			" min-height: 28px;"
			"}"
			"QComboBox QAbstractItemView::item:selected {"
			" background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #8d5a2d, stop:1 #5c3d1d);"
			" color: #fffef7;"
			"}"
			"QPushButton {"
			" background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #5a3c1f, stop:0.5 #31231a, stop:1 #211916);"
			" border: 1px solid #d8af62;"
			" border-radius: 12px;"
			" color: #fcecc2;"
			" padding: 9px 16px;"
			" font-weight: 700;"
			"}"
			"QPushButton:hover {"
			" background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #745027, stop:0.5 #453323, stop:1 #2a201d);"
			"}"
			"QProgressBar {"
			" border: 1px solid #d8af62;"
			" background: rgba(20, 26, 31, 0.9);"
			" border-radius: 10px;"
			" text-align: center;"
			" color: #fff4d5;"
			"}"
			"QProgressBar::chunk {"
			" background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6c3f1d, stop:0.5 #d3a65b, stop:1 #9d6d35);"
			" border-radius: 9px;"
			"}"
			"QScrollArea {"
			" border: none;"
			" border-radius: 0;"
			" background: transparent;"
			"}"
			"QLabel#preview {"
			" background: transparent;"
			" border: none;"
			" border-radius: 0;"
			" color: #f9f0cf;"
			" font-weight: 700;"
			" letter-spacing: 1.2px;"
			" qproperty-alignment: AlignCenter;"
			"}"
			"QCheckBox, QRadioButton { color: #f4e8c8; }"
		)
		self.preview.setObjectName("preview")
		self.preview_scroll.setStyleSheet(
			"QScrollArea {"
			" border: none;"
			" border-radius: 0;"
			" background: transparent;"
			"}"
		)

	def insert_subject_suggestion(self, suggestion: str) -> None:
		text = self.subject_input.text()
		last_space = max(text.rfind(" "), text.rfind("\t"))
		prefix = text[: last_space + 1]
		self._suppress_subject_completion = True
		self.subject_input.setText(prefix + suggestion + " ")
		self._suppress_subject_completion = False
		self.subject_input.setCursorPosition(len(self.subject_input.text()))
		self.subject_completer.popup().hide()

	def show_subject_suggestions(self) -> None:
		if not self.subject_input.text():
			return
		self.subject_completer.complete(self.subject_input.rect())

	def update_subject_suggestions(self, text: str) -> None:
		if self._suppress_subject_completion:
			return
		popup = self.subject_completer.popup()
		if not text:
			self.subject_suggestions.setStringList([])
			self.subject_completer.setCompletionPrefix("")
			popup.hide()
			return
		parts = text.split()
		current_word = parts[-1].lower() if parts else ""
		is_new_word = text.endswith((" ", "\t")) or not current_word
		matches = (
			SUBJECT_WORD_SUGGESTIONS
			if is_new_word
			else [word for word in SUBJECT_WORD_SUGGESTIONS if word.lower().startswith(current_word)]
		)
		if not matches:
			matches = SUBJECT_WORD_SUGGESTIONS
		popup.hide()
		self.subject_suggestions.setStringList(matches)
		self.subject_completer.setCompletionPrefix("" if is_new_word else current_word)
		QTimer.singleShot(0, self.show_subject_suggestions)

	def generate_image(self) -> None:
		subject = self.subject_input.text().strip()
		if not subject:
			QMessageBox.warning(self, "Нужен сюжет", "Введите описание объекта или сюжета изображения.")
			return

		prompt = ", ".join(
			FEATURE_TRANSLATIONS.get(combo.currentText(), translate_subject(combo.currentText()))
			for label, combo in self.fields.items()
			if label not in {"Соотношение сторон", "Качество"}
		)
		self.status.setText("Перевод запроса...")
		english_subject = translate_prompt_text(subject)
		prompt = (
			f"{english_subject}, main subject, clearly visible and recognizable. "
			f"The image must contain: {english_subject}. {prompt}. "
			"One coherent scene, accurate objects, detailed composition."
		)
		if "ship" in english_subject and ("shipwreck" in english_subject or "sinking" in english_subject):
			prompt += " A large damaged ship sinking in rough ocean waves, broken mast, flooded deck, dramatic stormy sea."
		portrait_words = ("портрет", "лицо", "человек", "женщина", "мужчина", "девушка", "парень")
		if any(word in subject.lower() for word in portrait_words):
			prompt += ", realistic natural face, symmetrical eyes, detailed eyes, natural skin texture, correct facial anatomy"
		size = self.fields["Соотношение сторон"].currentData()
		steps = self.fields["Качество"].currentData()

		self.generate_button.setEnabled(False)
		self.original_pixmap = QPixmap()
		self.preview.clear()
		self.preview_title.setText("Примеры")
		self.preview_offset = QPoint(0, 0)
		self.zoom_factor = 1.0
		if self.video_backdrop.image_paths:
			self.video_backdrop.image_widget.show()
			self.video_backdrop.overlay.show()
			self.video_backdrop.image_timer.start(10000)
		self.progress_bar.setValue(0)
		self.status.setText("Запуск генерации... | прошло 00:00")
		self.thread = QThread(self)
		self.worker = ImageWorker(prompt, size, steps)
		self.worker.moveToThread(self.thread)
		self.thread.started.connect(self.worker.run)
		self.worker.finished.connect(self.show_image)
		self.worker.failed.connect(self.show_error)
		self.worker.cancelled.connect(self.generation_cancelled)
		self.worker.progress.connect(self.update_progress)
		self.worker.finished.connect(self.thread.quit)
		self.worker.failed.connect(self.thread.quit)
		self.worker.cancelled.connect(self.thread.quit)
		self.thread.finished.connect(self.generation_finished)
		self.stop_button.setEnabled(True)
		self.thread.start()

	def stop_generation(self) -> None:
		if self.worker is None:
			return
		self.stop_button.setEnabled(False)
		self.status.setText("Остановка генерации после текущего шага...")
		self.worker.request_stop()

	def show_image(self, image_data: bytes, elapsed: float) -> None:
		pixmap = QPixmap()
		if not pixmap.loadFromData(image_data, "PNG"):
			self.show_error("Не удалось открыть полученное изображение")
			return
		image_directory = os.path.join(os.path.dirname(__file__), "image")
		os.makedirs(image_directory, exist_ok=True)
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
		image_path = os.path.join(image_directory, f"image_{timestamp}.png")
		if not pixmap.save(image_path, "PNG"):
			self.show_error("Не удалось сохранить сгенерированное изображение")
			return
		self.original_pixmap = pixmap
		self.video_backdrop.image_timer.stop()
		self.video_backdrop.image_widget.hide()
		self.video_backdrop.overlay.hide()
		self.zoom_factor = 1.0
		self.preview_offset = QPoint(0, 0)
		self.preview_dragging = False
		self.preview.clear()
		self.preview_title.setText("Ваше изображение")
		self.update_zoom()
		self.preview.update()
		self.center_preview()
		self.status.setText("Изображение готово")
		self.progress_bar.setValue(100)
		self.download_button.setEnabled(True)
		self.add_capybara_button.setEnabled(True)
		self.report.setText(
			f"Отчет: генерация заняла {ImageWorker.format_duration(elapsed)}. "
			f"Изображение сохранено: {image_path}. "
			"Для улучшения попробуйте повысить качество, уточнить сюжет и выбрать "
			"более подходящие стиль, освещение и композицию."
		)

	def add_capybara(self) -> None:
		if self.original_pixmap.isNull():
			return
		asset_path = os.path.join(os.path.dirname(__file__), "capybara_no_background.png")
		capybara = QPixmap(asset_path)
		if capybara.isNull():
			self.show_error("Не удалось открыть изображение капибары")
			return
		image = self.original_pixmap.copy()
		target_width = max(80, int(image.width() * 0.28))
		capybara = capybara.scaledToWidth(target_width, Qt.TransformationMode.SmoothTransformation)
		margin = max(20, int(image.width() * 0.035))
		position = QPoint(image.width() - capybara.width() - margin, image.height() - capybara.height() - margin)
		painter = QPainter(image)
		painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
		painter.drawPixmap(position, capybara)
		painter.end()
		self.original_pixmap = image
		self.zoom_factor = 1.0
		self.preview_offset = QPoint(0, 0)
		self.update_zoom()
		self.center_preview()
		self.status.setText("Капибара добавлена на изображение")
		self.report.setText("Отчет: прозрачная капибара добавлена в правый нижний угол изображения.")

	def eventFilter(self, obj, event):
		if obj is self.preview:
			if event.type() == QEvent.Type.Wheel:
				self.handle_preview_wheel(event)
				return True
			if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
				if self.original_pixmap.isNull():
					return False
				self.preview_dragging = True
				self.preview_drag_start = event.position().toPoint()
				self.preview_drag_origin = self.preview.pos()
				self.preview.setCursor(Qt.CursorShape.ClosedHandCursor)
				return True
			if event.type() == QEvent.Type.MouseMove and self.preview_dragging:
				delta = event.position().toPoint() - self.preview_drag_start
				self.preview_offset = self.preview_drag_origin + delta
				self.preview.move(self.preview_offset)
				return True
			if event.type() == QEvent.Type.MouseButtonRelease and self.preview_dragging:
				self.preview_dragging = False
				self.preview.setCursor(Qt.CursorShape.OpenHandCursor)
				return True
		return super().eventFilter(obj, event)

	def handle_preview_wheel(self, event) -> None:
		if self.original_pixmap.isNull():
			return
		old_zoom = self.zoom_factor
		cursor = event.position().toPoint()
		anchor = cursor - self.preview_offset
		new_zoom = old_zoom * (1.1 if event.angleDelta().y() > 0 else 0.9)
		self.zoom_factor = max(0.25, min(4.0, new_zoom))
		self.update_zoom()
		if old_zoom != self.zoom_factor:
			new_anchor = QPoint(
				int(anchor.x() * (self.zoom_factor / old_zoom)),
				int(anchor.y() * (self.zoom_factor / old_zoom)),
			)
			self.preview_offset = cursor - new_anchor
			self.clamp_preview_offset()
			self.preview.move(self.preview_offset)

	def center_preview(self) -> None:
		if self.original_pixmap.isNull() or not hasattr(self, "preview_scroll") or self.preview_scroll is None:
			return
		viewport_size = self.preview_scroll.viewport().size()
		image_width = self.preview.width()
		image_height = self.preview.height()
		if image_width <= viewport_size.width():
			self.preview_offset.setX((viewport_size.width() - image_width) // 2)
		else:
			self.preview_offset.setX(0)
		if image_height <= viewport_size.height():
			self.preview_offset.setY((viewport_size.height() - image_height) // 2)
		else:
			self.preview_offset.setY(0)
		self.preview.move(self.preview_offset)

	def clamp_preview_offset(self) -> None:
		if not hasattr(self, "preview_scroll") or self.preview_scroll is None:
			return
		viewport_size = self.preview_scroll.viewport().size()
		if self.preview.width() <= viewport_size.width():
			self.preview_offset.setX((viewport_size.width() - self.preview.width()) // 2)
		else:
			max_x = max(0, self.preview.width() - viewport_size.width())
			self.preview_offset.setX(min(0, max(self.preview_offset.x(), -max_x)))
		if self.preview.height() <= viewport_size.height():
			self.preview_offset.setY((viewport_size.height() - self.preview.height()) // 2)
		else:
			max_y = max(0, self.preview.height() - viewport_size.height())
			self.preview_offset.setY(min(0, max(self.preview_offset.y(), -max_y)))

	def reset_zoom(self) -> None:
		self.zoom_factor = 1.0
		self.preview_offset = QPoint(0, 0)
		self.update_zoom()
		self.center_preview()

	def update_zoom(self, value: int | None = None) -> None:
		if value is not None:
			self.zoom_factor = max(0.25, min(4.0, value / 100))
		if not self.original_pixmap.isNull():
			size = self.original_pixmap.size()
			viewport_size = self.preview_scroll.viewport().size()
			fit_size = size.scaled(viewport_size, Qt.AspectRatioMode.KeepAspectRatio)
			scaled = self.original_pixmap.scaled(
				max(1, int(fit_size.width() * self.zoom_factor)),
				max(1, int(fit_size.height() * self.zoom_factor)),
				Qt.AspectRatioMode.KeepAspectRatio,
				Qt.TransformationMode.SmoothTransformation,
			)
			self.preview.clear()
			self.preview.setPixmap(scaled)
			display_size = viewport_size if self.zoom_factor == 1.0 else scaled.size()
			self.preview.resize(display_size)
			self.preview_scroll.setHorizontalScrollBarPolicy(
				Qt.ScrollBarPolicy.ScrollBarAlwaysOff
				if self.zoom_factor == 1.0
				else Qt.ScrollBarPolicy.ScrollBarAsNeeded
			)
			self.preview_scroll.setVerticalScrollBarPolicy(
				Qt.ScrollBarPolicy.ScrollBarAlwaysOff
				if self.zoom_factor == 1.0
				else Qt.ScrollBarPolicy.ScrollBarAsNeeded
			)
			self.clamp_preview_offset()
			self.preview.move(self.preview_offset)

	def download_image(self) -> None:
		if self.original_pixmap.isNull():
			return
		file_path, selected_filter = QFileDialog.getSaveFileName(
			self,
			"Скачать изображение",
			"generated_image.png",
			"PNG (*.png);;JPEG (*.jpg *.jpeg)",
		)
		if not file_path:
			return
		resolutions = ["Исходное", "50%", "75%", "150%", "200%"]
		resolution, accepted = QInputDialog.getItem(
			self, "Разрешение файла", "Выберите разрешение:", resolutions, 0, False
		)
		if not accepted:
			return
		percent = {"Исходное": 100, "50%": 50, "75%": 75, "150%": 150, "200%": 200}[resolution]
		image = self.original_pixmap
		if percent != 100:
			size = image.size()
			image = image.scaled(int(size.width() * percent / 100), int(size.height() * percent / 100), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
		format_name = "JPEG" if "JPEG" in selected_filter else "PNG"
		if not image.save(file_path, format_name):
			self.show_error("Не удалось сохранить изображение")
			return
		self.report.setText(f"Отчет: файл сохранен как {format_name}, разрешение {resolution}.")

	def update_progress(self, value: int, message: str) -> None:
		self.progress_bar.setValue(value)
		self.status.setText(message)

	def show_error(self, message: str) -> None:
		self.status.setText(f"Ошибка: {message}")
		QMessageBox.critical(self, "Ошибка генерации", message)

	def generation_finished(self) -> None:
		self.generate_button.setEnabled(True)
		self.stop_button.setEnabled(False)
		self.worker = None
		self.thread = None

	def generation_cancelled(self) -> None:
		self.progress_bar.setValue(0)
		self.status.setText("Генерация остановлена")
		self.report.setText("Отчет: генерация отменена пользователем.")


def main() -> None:
	app = QApplication(sys.argv)
	window = ImageGeneratorWindow()
	window.showMaximized()
	sys.exit(app.exec())


if __name__ == "__main__":
	main()
