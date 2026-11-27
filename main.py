from groq import generate_response

import io
import streamlit as st
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
import os


blockedwords = [
    'porn', 'nude', 'sexual', 'rape', 'kill', 'bomb', 'terrorist'
]


CSS = """
<style>
.history-wrap {max-height: 420px; overflow-y: auto; padding-right: 6px;}
.qa-card{
    border: 1px solid #e6e6e6;
    background: #ffffff;
    border-radius: 10px;
    padding: 14px 16px;
    margin: 10px 0;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}
.q{font-weight: 700; color: #0a6ebd; margin-bottom: 8px;}
.a{white-space: pre-wrap; color: #333; line-height: 1.5;}
</style>
"""


SYSTEM_PROMPT= """You are a Math Mastermind. For every math problem: Show step-by-step solution.  Explain Reasoning.   Give alternative method if possible.   verify answer if possible.   use proper notation.   break complex problems into parts."""




def math_generate(problem: str, level: str, temperature=0.1, max_tokens=1024) -> str:
    prompt = f"{SYSTEM_PROMPT}\n\nMath Problem ({level}): {problem}"
    return generate_response(prompt, temperature=temperature, max_tokens=max_tokens)

def export_bytes(history):
    text = "".join([f"Q{i}: {h['question']}\nA{i}: {h['answer']}\n\n" for i, h in enumerate(history, 1)])
    return io.BytesIO(text.encode("utf-8"))


def export_txt(history):
    txt = "\n\n".join([f"Q{i}: {h['q']}\nA{i}: {h['a']}" for i,h in enumerate(history, 1)])
    return io.BytesIO(txt.encode("utf-8"))

def run_math_mastermind():
    st.set_page_config(page_title="Math Mastermind", layout="centered")
    st.title("Math Mastermind")
    st.write("Solve any math problem with detailed step-by-step explanations. ")

    with st.expander(" Examples"):
        st.markdown(
            
'- Algebra: "Solve 2x² + 5x − 3 = 0"\n'

'- Calculus: "Derivative of sin(x²) + ln(x)"\n'

'- Geometry: "Area of triangle (0,0),(3,4),(6,0)"\n'

'- Probability: "P(sum=7 with two dice)"'
        )

    st.session_state.setdefault("history", [])
    st.session_state.setdefault("k", 0)

    c1, c2 = st.columns([1,2])
    if c1.button(" Clear"):
        st.session_state.history = [];
        st.rerun()
    if st.session_state.history:
        c2.download_button(" Export", export_txt(st.session_state.history),
                           "Math_Mastermind_Solutions.txt", "text/plain")
    with st.form("math_form", clear_on_submit=True):
        q=st.text_area(" Enter your math problem:", height=100,
                       placeholder="Example: Sove X**2 + 5x + 6 = 0",
                       key=f"q_{st.session_state.k}")
        a,b=st.columns([3,1])
        solve = a.form_submit_button(" Solve", use_container_width=True)
        level = b.selectbox("Level", ["Basic", "Intermediate", "Advanced"], index=1)

        if solve:
            if not q.strip(): st.warning(" Enter a problem first. ")
            else:
                with st.spinner("Solving..."):
                    ans=math_generate(q.strip(), level)
                st.session_state.history.insert(0, {"q":q.strip(), "a":ans, "lvl": level})
                st.session_state.k +=1;
                st.rerun()
    if not st.session_state.history: return
    st.markdown("### 🧾 Solution History (Latest First)")
    st.markdown("""<style>
    .box{max-height:500px;overflow-y:auto;border:2px solid #4CAF50;padding:12px;background:#f7fbff;border-radius:10px}
    .q{font-weight:700;color:#2E7D32;margin-top:12px}
    .lvl{display:inline-block;background:#FF9800;color:#fff;padding:2px 8px;border-radius:12px;font-size:12px;margin-left:8px}
    .a{white-space:pre-wrap;color:#1B5E20;background:#fff;padding:10px;border-radius:8px;border-left:4px solid #4CAF50;margin:6px 0 14px}
    </style>""", unsafe_allow_html=True)

    html = '<div class="box">'
    for i, h in enumerate(st.session_state.history, 1):
        html += f'<div class="q">Q{i}: {h["q"]}<span class="lvl">{h["lvl"]}</span></div>'
        html += f'<div class="a">{h["a"]}</div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)

def load_model():
    model_id = 'runwayml/stable-diffusion-v1-5'
    pipe=StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32)
    pipe=pipe.to('cpu')
    return pipe
    

def run_safe_ai_image_generator():
    st.set_page_config(
        page_title='ai image generator',
        page_icon = '🫶',
        layout='centered'
    )
    st.title('ai image generator')
    st.subheader('create a beautful ai image using text prompts')
    st.write(
        'enter your imagination below and let ai generate an image for you')
    prompt=st.text_area(
        'enter your image prompt:',
        placeholder = 'example: a beautiful sunset over mountains...',
        height=120
    )
    if st.button('generate image', use_container_width=True):
        if not prompt.strip():
            st.warning('please enter an image prompt')
        elif any(word in prompt.lower() for word in blockedwords)  :
            st.error('unsafe prompt')
        else:
            try:
                with st.spinner('loading ai model and generating image...'):
                    pipe=load_model()
                    image=pipe(
                        prompt,
                        num_interference_steps = 20
                    ).images[0]
                st.success('image generated succesfully')
                st.image(
                    image,
                    caption='your ai generated image',
                    use_container_widt=True
                )
                with open('generated_image.png','rb') as file:
                    st.dpwnloadbutton(
                        label='downloaded image',
                        data=file,
                        filename='generated_image.png',
                        mime='image/png',
                        use_container_width=True
                    )
            except Exception as e:
                st.error(f'something went wrong: {e}')
            st.divider()

def run_ai_teaching_assistant():
    st.set_page_config(page_title="AI Teaching Assistant", layout="centered")
    st.title("🤖 AI Teaching Assistant")
    st.write("Ask me anything about various subjects, and I'll provide an insightful answer.")
    st.session_state.setdefault("history", [])

    col_clear, col_export = st.columns([1, 2])
    with col_clear:
        if st.button("🧹 Clear Conversation"):
            st.session_state.history = []
            st.rerun()
    with col_export:
        if st.session_state.history:
            st.download_button(
                label="📤 Export Chat History",
                data=export_bytes(st.session_state.history),
                file_name="AI_Teaching_Assistant_Conversation.txt",
                mime="text/plain",
            )

    user_input = st.text_input("Enter your question here:")
    if st.button("Ask"):
        q = user_input.strip()
        if q:
            with st.spinner("Generating AI response..."):
                a = generate_response(q, temperature=0.3)
            st.session_state.history.insert(0, {"question": q, "answer": a})
            st.rerun()
        else:
            st.warning("⚠️ Please enter a question before clicking Ask.")

    st.markdown("### Conversation History")
    st.markdown(CSS, unsafe_allow_html=True)

    cards = []
    for i, h in enumerate(st.session_state.history, 1):
        cards.append(f'<div class="qa-card"><div class="q">Q{i}: {h["question"]}</div><div class="a">{h["answer"]}</div></div>')
    st.markdown('<div class="history-wrap">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def main():
    st.sidebar.title("Choose AI Feature")
    opt = st.sidebar.selectbox("",["AI Teaching Assistant", "Math Mastermind", "Safe AI Image Generator"])
    if opt == "AI Teaching Assistant": run_ai_teaching_assistant()
    elif opt == "Math Mastermind": run_math_mastermind()
    else: run_safe_ai_image_generator()

if __name__ == "__main__":
    main()