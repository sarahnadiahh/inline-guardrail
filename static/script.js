const guardrailToggle = document.getElementById("guardrailToggle");
const guardrailStatus = document.getElementById("guardrailStatus");

const checkButton = document.getElementById("checkButton");
const contextInput = document.getElementById("context");
const responseInput = document.getElementById("response");

const resultCard = document.getElementById("resultCard");
const sentenceResults = document.getElementById("sentenceResults");
const overallVerdict = document.getElementById("overallVerdict");
const totalLatency = document.getElementById("totalLatency");

guardrailToggle.addEventListener("change", () => {
    guardrailStatus.textContent =
        guardrailToggle.checked ? "ON" : "OFF";
});

checkButton.addEventListener("click", async () => {

    const context = contextInput.value.trim();
    const response = responseInput.value.trim();

    if (!context || !response) {
        alert("Please enter both the verified context and the LLM response.");
        return;
    }

    if (!guardrailToggle.checked) {

        resultCard.classList.remove("hidden");

        sentenceResults.innerHTML = `
            <div class="sentence-result">
                <div class="sentence-header">
                    <span>Guardrail Disabled</span>
                </div>

                <p class="sentence-text">
                    ${escapeHTML(response)}
                </p>
            </div>
        `;

        overallVerdict.textContent = "Guardrail OFF";
        overallVerdict.className = "";

        totalLatency.textContent = "Not checked";

        checkButton.disabled = false;
        checkButton.textContent = "Check Response";

        return;
    }

    checkButton.disabled = true;
    checkButton.textContent = "Checking...";

    sentenceResults.innerHTML = "";
    resultCard.classList.add("hidden");

    const sentences =
        response.match(/[^.!?]+[.!?]+|[^.!?]+$/g) || [response];

    const cleanSentences = sentences
        .map(sentence => sentence.trim())
        .filter(Boolean);

    try {

        const startTime = performance.now();

        const results = await Promise.all(

            cleanSentences.map(async (sentence) => {

                const result = await fetch("/v1/guardrail", {

                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify({
                        context: context,
                        response: sentence
                    })

                });

                if (!result.ok) {
                    throw new Error("Guardrail request failed.");
                }

                const data = await result.json();

                return {
                    sentence,
                    ...data
                };

            })

        );

        const endTime = performance.now();
        const totalElapsed = endTime - startTime;

        let blockedCount = 0;

        sentenceResults.innerHTML = "";

        results.forEach(data => {

            if (data.verdict === "BLOCK") {
                blockedCount++;
            }

            const sentenceCard = document.createElement("div");

            sentenceCard.classList.add("sentence-result");

            if (data.verdict === "PASS") {

                sentenceCard.classList.add("sentence-pass");

                sentenceCard.innerHTML = `
                    <div class="sentence-header">
                        <span class="status-icon">✓</span>
                        <span class="status pass">
                            Supported
                        </span>
                    </div>

                    <p class="sentence-text">
                        ${escapeHTML(data.sentence)}
                    </p>

                    <div class="sentence-details">
                        Confidence:
                        ${(data.confidence * 100).toFixed(2)}%
                        ·
                        ${data.latency_ms.toFixed(2)} ms
                    </div>
                `;

            } else {

                sentenceCard.classList.add("sentence-block");

                sentenceCard.innerHTML = `
                    <div class="sentence-header">
                        <span class="status-icon">⚠</span>
                        <span class="status block">
                            Possible Hallucination
                        </span>
                    </div>

                    <p class="sentence-text">
                        ${escapeHTML(data.sentence)}
                    </p>

                    <div class="sentence-details">
                        Confidence:
                        ${(data.confidence * 100).toFixed(2)}%
                        ·
                        ${data.latency_ms.toFixed(2)} ms
                    </div>
                `;
            }

            sentenceResults.appendChild(sentenceCard);
        });


        resultCard.classList.remove("hidden");


        if (blockedCount > 0) {

            overallVerdict.textContent =
                `⚠ ${blockedCount} suspicious claim(s) detected`;

            overallVerdict.className = "block";

        } else {

            overallVerdict.textContent =
                "✓ All claims supported";

            overallVerdict.className = "pass";

        }


        totalLatency.textContent =
            totalElapsed.toFixed(2) + " ms";


    } catch (error) {

        console.error(error);

        alert(
            "Something went wrong while checking the response."
        );

    } finally {

        checkButton.disabled = false;
        checkButton.textContent = "Check Response";

    }

});


function escapeHTML(text) {

    const div = document.createElement("div");

    div.textContent = text;

    return div.innerHTML;

}