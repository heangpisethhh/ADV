"""Group 4 BLEU Score live demonstration, built with Streamlit."""
import streamlit as st
from bleu_core import calculate_bleu, tokenize

st.set_page_config(page_title='Group 4 | BLEU Score Demo', page_icon='📊', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1120px; padding-top: 2rem;}
.big-note {padding: 1rem 1.2rem; border-radius: 12px; background: #e9f2ff; color: #17345c;}
</style>''', unsafe_allow_html=True)
st.title('BLEU Score · Interactive Demo')
st.caption('Group 4 — LLM Performance Evaluation | How similar is AI-generated text to a reference?')

examples = {
    'Close match (missing a word)': (
        'the cat is sitting on the mat', 'the cat is on the mat'),
    'Perfect match': (
        'the cat is sitting on the mat', 'the cat is sitting on the mat'),
    'Different wording (similar meaning)': (
        'the child is happy', 'the kid feels joyful'),
    'Too short (brevity penalty)': (
        'the cat is sitting on the mat', 'the cat'),
    'Changed word order': (
        'the cat chased the dog through the garden',
        'the dog chased the cat through the garden'),
}

choice = st.selectbox('Select a ready-made example', list(examples))
reference_default, candidate_default = examples[choice]
left, right = st.columns(2)
with left:
    reference = st.text_area('Reference text (human / gold-standard)', value=reference_default, height=110)
with right:
    candidate = st.text_area('Candidate text (AI-generated output)', value=candidate_default, height=110)

opts1, opts2 = st.columns(2)
with opts1:
    max_n = st.slider('Maximum N-gram', min_value=1, max_value=4, value=4)
with opts2:
    smooth = st.selectbox('Smoothing', ['add-one', 'none'],
                          format_func=lambda v: 'Add-one (good for short demos)' if v == 'add-one' else 'None (unsmoothed)')

try:
    result = calculate_bleu(candidate, reference, max_n, smooth)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.divider()
st.subheader('1. BLEU score and length penalty')
a, b, c, d = st.columns(4)
a.metric('BLEU', f'{result.score*100:.2f} / 100')
b.metric('Brevity penalty', f'{result.bp:.4f}')
c.metric('Candidate words', result.candidate_length)
d.metric('Reference words', result.reference_length)
st.progress(result.score, text=f'BLEU = {result.score:.4f} on a 0–1 scale')
if result.candidate_length < result.reference_length:
    st.info('The candidate is shorter than the reference, so the brevity penalty decreases BLEU.')
else:
    st.info('The candidate is at least as long as the reference, so the brevity penalty is 1.')

st.subheader('2. Modified n-gram precision')
precision_rows = [
    {'N-gram': f'{d.order}-gram', 'Clipped matches': d.matched,
     'Candidate n-grams': d.total, 'Precision (%)': round(d.precision*100, 2)}
    for d in result.details
]
st.dataframe(precision_rows, use_container_width=True, hide_index=True)
st.bar_chart({f'{d.order}-gram': d.precision*100 for d in result.details},
             y_label='Precision (%)', horizontal=True)

st.subheader('3. Inspect the matching phrases')
order = st.selectbox('Choose n-gram length to inspect', [d.order for d in result.details],
                     format_func=lambda n: f'{n}-gram')
selected = result.details[order-1]
st.dataframe(selected.phrases, use_container_width=True, hide_index=True)
st.caption('“Clipped matches” prevents repeated candidate phrases from getting credit more times than they appear in the reference.')

with st.expander('See the calculation formula'):
    st.latex(r'BP = \begin{cases}1 & c \geq r \\ e^{1-r/c} & c < r\end{cases}')
    st.latex(r'BLEU = BP \cdot \exp\left(\frac{1}{N}\sum_{n=1}^{N}\ln(p_n)\right)')
    st.write(f'Here: c = {result.candidate_length}, r = {result.reference_length}, N = {result.effective_order}, BP = {result.bp:.4f}.')
    st.write('Precision values: ' + ', '.join(f'p{d.order}={d.precision:.4f}' for d in result.details))
    st.caption('When smoothing is add-one, pₙ = (clipped matches + 1)/(candidate n-grams + 1). Otherwise pₙ = matches/total.')

st.divider()
st.markdown('''<div class="big-note"><b>Key takeaway:</b> BLEU measures overlap of word sequences, not factual correctness or meaning. A valid paraphrase can score poorly. For official machine-translation benchmarking, use corpus BLEU with a standardized implementation such as SacreBLEU.</div>''', unsafe_allow_html=True)
st.caption('Educational implementation: lowercase word tokenization, one reference, effective-order sentence BLEU; add-one smoothing is not the original BLEU specification.')
