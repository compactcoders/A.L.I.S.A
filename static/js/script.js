let sentences = window.SENTENCES || ["I was driving my car this evening."];

const sentenceBox = document.getElementById("sentenceBox");
const recordBtn = document.getElementById("recordBtn");
const recCircle = document.getElementById("recCircle");
const wordList = document.getElementById("wordList");
const scoreValue = document.getElementById("scoreValue");
const sentenceSim = document.getElementById("sentenceSim");
const refineBtn = document.getElementById("refineBtn");
const nextBtn = document.getElementById("nextBtn");
const retryLocal = document.getElementById("retryLocal");
const nextLocal = document.getElementById("nextLocal");

let currentIndex = 0;
sentenceBox.innerText = sentences[currentIndex];

let mediaRecorder = null;
let chunks = [];

function setRecordingState(isRecording){
  if(isRecording){
    recordBtn.classList.add("recording");
    recordBtn.innerText = "Stop Recording";
  } else {
    recordBtn.classList.remove("recording");
    recordBtn.innerText = "Record Now";
  }
}

// Recording flow
recordBtn.onclick = async () => {
  if(!mediaRecorder || mediaRecorder.state === "inactive"){
    // start
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    chunks = [];
    mediaRecorder.ondataavailable = e => chunks.push(e.data);
    mediaRecorder.onstop = async () => {
      const blob = new Blob(chunks, { type: chunks[0]?.type || "audio/webm" });
      // Create file and send to backend
      const file = new File([blob], "recording.webm", { type: blob.type });

      const fd = new FormData();
      fd.append("audio", file);
      fd.append("expected_idx", String(currentIndex));

      // Show loading
      scoreValue.innerText = "Analyzing...";
      sentenceSim.innerText = "";

      try {
        const res = await fetch("/analyze", { method: "POST", body: fd });
        const data = await res.json();
        if(data.error){
          alert("Server error: " + data.error);
          return;
        }
        // update UI
        scoreValue.innerText = data.overall_phoneme_similarity + "%";
        sentenceSim.innerText = `Sentence similarity: ${data.sentence_similarity}%`;
        // expected word phonemes list (display)
        wordList.innerHTML = "";
        for(let i=0;i<data.comparison.length;i++){
          const it = data.comparison[i];
          const row = document.createElement("div");
          row.className = "word-row";
          const left = document.createElement("div");
          left.className = "left";
          const dot = document.createElement("span");
          dot.className = "dot " + (it.match ? "green" : "red");
          const meta = document.createElement("div");
          meta.innerHTML = `<div class="meta"><strong>Expected:</strong> ${it.expected}</div>
                            <div class="meta"><strong>Predicted:</strong> ${it.predicted || "—"}</div>`;
          left.appendChild(dot);
          left.appendChild(meta);

          const right = document.createElement("div");
          right.className = "right";
          right.innerHTML = `<div class="score">${it.score}%</div><div class="play">🔊</div>`;

          row.appendChild(left);
          row.appendChild(right);
          wordList.appendChild(row);
        }

      } catch(err){
        alert("Request failed: " + err.message);
      }
    };
    mediaRecorder.start();
    setRecordingState(true);
  } else {
    // stop
    mediaRecorder.stop();
    setRecordingState(false);
  }
};

// refine & next logic
refineBtn.onclick = () => {
  // simply reset right panel
  scoreValue.innerText = "—";
  sentenceSim.innerText = "";
  wordList.innerHTML = "";
};

nextBtn.onclick = () => {
  currentIndex = (currentIndex + 1) % sentences.length;
  sentenceBox.innerText = sentences[currentIndex];
  refineBtn.onclick(); // reset
};

retryLocal.onclick = () => {
  sentenceBox.innerText = sentences[currentIndex];
  refineBtn.onclick();
};

nextLocal.onclick = () => {
  nextBtn.onclick();
};
