''' eznlp - Easy Natural Language Processing Functions for Python. '''

from ktrain import text
import os
import re
import urllib.request
import shutil
import tempfile
from pathlib import Path
import textract
from concurrent.futures import ProcessPoolExecutor
import requests
from urllib.parse import quote_plus

def get_text(target, is_url=False):
	"""
	Return Unicode text from a local file supported by textract or a text URL.
	Use the response charset for URLs and default to UTF-8 for unlabelled data.
	"""
	if is_url:
		with urllib.request.urlopen(target, timeout=30) as response:
			data = response.read()
			encoding = response.headers.get_content_charset()
	else:
		data = textract.process(target)
		encoding = None
	if encoding in (None, 'utf-8', 'utf8'):
		encoding = 'utf-8-sig'
	return data if isinstance(data, str) else data.decode(encoding)

def summarize(string):
	'''
	Summarize the given [string].
	'''
	ts = text.TransformerSummarizer()
	return ts.summarize(string)

def sentiment(string):
	'''
	Determine whether a text is positive or negative.
	Derived from https://nbviewer.jupyter.org/github/amaiya/ktrain/blob/master/examples/text/zero_shot_learning_with_nli.ipynb
	'''
	zsl = text.ZeroShotClassifier()
	res = zsl.predict(
		string,
		labels=['negative', 'positive'],
		include_labels=True,
		nli_template="The article is {}."
	)
	return res

def subjects(string, string_list):
	'''
	Determine whether [string] is about the given subjects in [string_list].
	'''
	zsl = text.ZeroShotClassifier()
	res = zsl.predict(
		string,
		labels=string_list,
		include_labels=True,
		nli_template="The article is about {}."
	)
	return res

def _index_snapshot(folder, rebuild):
	"""Reject unrelated destinations and notice changes during a rebuild."""
	if folder.is_symlink():
		raise ValueError('The index directory cannot be a symbolic link')
	if not folder.exists():
		return None
	if not rebuild or not folder.is_dir():
		raise ValueError(f'Index path already exists: {folder}')

	# Only replace a dedicated directory containing the standard Whoosh files.
	snapshot = []
	has_toc = False
	for path in sorted(folder.iterdir()):
		is_toc = re.fullmatch(r'_MAIN_[0-9]+\.toc', path.name)
		is_segment = re.fullmatch(r'MAIN_[a-zA-Z0-9]+\.seg', path.name)
		if (path.is_symlink() or not path.is_file() or
				not (is_toc or is_segment or path.name == 'MAIN_WRITELOCK')):
			raise ValueError(f'Unexpected file in index directory: {path}')
		has_toc = has_toc or bool(is_toc)
		info = path.stat()
		snapshot.append((path.name, info.st_ino, info.st_size, info.st_mtime_ns))
	if snapshot and not has_toc:
		raise ValueError(f'Not a search index: {folder}')
	return snapshot

def search_make_index(docs_folder, index_folder, rebuild=False):
	"""
	Build a search index from UTF-8 text files, ordered by filename.
	Rebuild only a dedicated index directory. Keep the old index until the
	replacement has searchable passages and opens successfully.
	"""
	source = Path(docs_folder).resolve(strict=True)
	target = Path(index_folder).absolute()
	destination = target.resolve()
	if destination == source or destination in source.parents:
		raise ValueError('The index must not contain the source documents')
	before = _index_snapshot(target, rebuild)
	docs = [p.read_text(encoding='utf-8-sig') for p in sorted(source.iterdir())
			if p.suffix.lower() == '.txt' and p.is_file()]
	if not docs:
		raise ValueError('No text documents to index')

	target.parent.mkdir(parents=True, exist_ok=True)
	work = Path(tempfile.mkdtemp(prefix='.eznlp-', dir=target.parent))
	new, old = work / 'new', work / 'previous'
	installed = complete = False
	try:
		ix = text.SimpleQA.initialize_index(str(new))
		try:
			text.SimpleQA.index_from_list(
				docs, str(new), multisegment=True,
				procs=1 if len(docs) <= 4 else 4, breakup_docs=True
			)
			if not ix.doc_count():
				raise ValueError('No searchable passages in the input documents')
		finally:
			ix.close()

		if _index_snapshot(target, rebuild) != before:
			raise RuntimeError('The index changed during the rebuild')
		if before is not None:
			target.rename(old)
		new.rename(target)
		installed = True
		qa = text.SimpleQA(str(target))
		complete = True
		return qa
	except BaseException:
		if installed:
			target.rename(new)
		if old.exists():
			old.rename(target)
		raise
	finally:
		# A failed rollback must never delete the only remaining original.
		if complete or not old.exists():
			shutil.rmtree(work)

def search(qae, query, show_html=False):
	'''
	Answer [query] using the [qae] q&a object returned by search_make_index().
	If [show_html] is True, display html table of results (in jupyter or for inclusion in a web page).
	'''
	answers = qae.ask(query)
	if show_html:
		qae.display_answers(answers)
	return answers

def _predict_entities(doc):
	# Keep the model's TensorFlow mode change out of the caller.
	os.environ['DISABLE_V2_BEHAVIOR'] = '1'
	ner = text.shallownlp.NER()
	return set(ner.predict(doc, merge_tokens=True))

def named_entities(doc):
	"""Return unique (name, type) pairs. Propagate prediction errors to the caller."""
	# Drain large results and forward worker exceptions before joining the process.
	with ProcessPoolExecutor(max_workers=1) as pool:
		return pool.submit(_predict_entities, doc).result()

def _google_answer():
	'''
	Get semantic answers from google.
	This is a non-functional proof-of-concept.
	#TODO: complete one or more of these methods.
	'''
	question = 'how do you earn bitcoins?'
	# question = 'how much does energy storage cost?' #Has a featured snippet, https://google.com/search?q=how+much+does+energy+storage+cost
	# SERP API approach
	clean_q = quote_plus(question)
	query = f'https://serpapi.com/search.json?q={clean_q}&location=Dallas&hl=en&gl=us&source=test'
	r = requests.get(query)
	ans = r.json()
	just_snippets = [(f'ANSWER: {x["snippet"]}',f'PAGE: {x["title"]}',f'URL: {x["link"]}') for x in ans['organic_results']]
	related_questions = [x for x in ans['related_questions']]
	print(just_snippets)
	print(related_questions)
	# Parsing the raw HTML approach
	question = 'how much does energy storage cost?' #Has a featured snippet, https://google.com/search?q=how+much+does+energy+storage+cost
	clean_q = quote_plus(question)
	query = f'https://google.com/search?q={clean_q}'
	r = requests.get(query)
	raw_results = r.content; #it's there? but it's gross to parse.
	# Google custom search api approach
	#!pip install google-api-python-client
	from googleapiclient.discovery import build
	from keys import my_api_key,my_cse_id
	def google_search(search_term, api_key, cse_id, **kwargs):
		service = build("customsearch", "v1", developerKey=api_key)
		res = service.cse().list(q=search_term, cx=cse_id, **kwargs).execute()
		return res['items']
	results = google_search("how much does energy storage cost?",my_api_key,my_cse_id,num=10)
	print(results) # clean, but it's just the search results.
	# Using selenium approach. Fully capable but a horrible parsing challenge.
	from selenium import webdriver
	from selenium.webdriver.common.keys import Keys
	from selenium.webdriver.chrome.options import Options
	chrome_options = Options()
	chrome_options.add_argument("--window-size=1024x768")
	chrome_options.add_argument("--headless")
	chrome_options.add_argument('log-level=3') #ignore js exceptions
	driver = webdriver.Chrome(chrome_options=chrome_options)
	def ask_google_selenium(query):
		# Search for query
		query = query.replace(' ', '+')
		driver.get('http://www.google.com/search?q=' + query)
		# Get text from Google answer box
		#answer = driver.find_element_by_tag_name('body').text
		answer = driver.execute_script(
			"return document.elementFromPoint(arguments[0], arguments[1]);",
			350, 230).text
		return answer
	ask_google_selenium('price of bitcoin?')

def _get_sample_data():
	url_pge = 'https://drive.google.com/uc?export=download&id=13dd5nWDvdzrSf01d8g-tZzhh32ewZ-Rc'
	url_ev = 'https://drive.google.com/uc?export=download&id=1h-Hy2WP9V9Fk3qibTbFfK1fDo6TlCtTL'
	url_en_docs = 'https://drive.google.com/uc?export=download&id=1fJzsbxphNo_r95EyqV3swlgKQIXHxXl3'
	urllib.request.urlretrieve(url_en_docs, 'en_docs.zip')
	urllib.request.urlretrieve(url_pge, 'demo_doc.txt')
	urllib.request.urlretrieve(url_ev, 'ev_doc.txt')
	pge_doc = open('demo_doc.txt').read()
	ev_doc = open('ev_doc.txt').read()
	shutil.rmtree('en_docs', ignore_errors=True)
	os.system('unzip en_docs.zip -d en_docs')
	return pge_doc, ev_doc

def _run_all_tests():
	pge_doc, ev_doc = _get_sample_data()
	blarg = get_text('https://drive.google.com/uc?export=download&id=13dd5nWDvdzrSf01d8g-tZzhh32ewZ-Rc', is_url=True)
	named_entities(pge_doc)
	# following tests pass locally, break on GHA
	# summarize(pge_doc)
	# sentiment(pge_doc)
	# subjects(pge_doc, ['wildfires','energy','bacon','pge'])
	# ENINDEXDIR = './ENERGY_INDEX'
	# qae = search_make_index('./en_docs/', ENINDEXDIR, rebuild=True)
	# search(qae, 'How much does solar cost?')
	# search(qae, 'solar?')
	# search(qae, 'what are small modular nuclear reactors?')