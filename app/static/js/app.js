
/* ==================================================
   MOYUN - Frontend Interactions
   Nanjing Forestry University
================================================== */

document.addEventListener("DOMContentLoaded", function () {

    // =============================================
    // SECTION 01: DOM ELEMENTS
    // =============================================

    const input = document.getElementById("painting");

    const area = document.getElementById("dropArea");

    const selected = document.getElementById("selectedFile");

    const filename = document.getElementById("fileName");

    const remove = document.getElementById("removeFile");

    const form = document.getElementById("predictionForm");

    const button = document.getElementById("analyzeButton");


    // =============================================
    // SECTION 02: FILE VALIDATION
    // =============================================

    function validateFile(file) {

        if (!file) {
            return false;
        }

        const allowedTypes = [
            "image/jpeg",
            "image/png"
        ];

        if (!allowedTypes.includes(file.type)) {

            alert(
                "Unsupported image format. Please select JPG, JPEG or PNG."
            );

            return false;
        }

        const maximumSize = 12 * 1024 * 1024;

        if (file.size > maximumSize) {

            alert(
                "The image exceeds the maximum upload size of 12 MB."
            );

            return false;
        }

        return true;
    }


    // =============================================
    // SECTION 03: DISPLAY SELECTED FILE
    // =============================================

    function showSelectedFile(file) {

        if (!validateFile(file)) {

            input.value = "";

            selected.classList.add("d-none");

            return;
        }

        filename.textContent = file.name;

        selected.classList.remove("d-none");
    }


    // =============================================
    // SECTION 04: OPEN FILE SELECTOR
    // =============================================

    if (area && input) {

        area.addEventListener("click", function () {

            input.click();

        });


        input.addEventListener("change", function () {

            showSelectedFile(input.files[0]);

        });

    }


    // =============================================
    // SECTION 05: DRAG AND DROP
    // =============================================

    if (area && input) {

        area.addEventListener("dragover", function (event) {

            event.preventDefault();

            area.classList.add("drag-active");

        });


        area.addEventListener("dragleave", function () {

            area.classList.remove("drag-active");

        });


        area.addEventListener("drop", function (event) {

            event.preventDefault();

            area.classList.remove("drag-active");

            const file = event.dataTransfer.files[0];

            if (!file) {
                return;
            }

            if (!validateFile(file)) {
                return;
            }

            const transfer = new DataTransfer();

            transfer.items.add(file);

            input.files = transfer.files;

            showSelectedFile(file);

        });

    }


    // =============================================
    // SECTION 06: REMOVE SELECTED FILE
    // =============================================

    if (remove) {

        remove.addEventListener("click", function () {

            input.value = "";

            selected.classList.add("d-none");

        });

    }


    // =============================================
    // SECTION 07: FORM SUBMISSION
    // =============================================

    if (form) {

        form.addEventListener("submit", function (event) {

            if (!input || !input.files.length) {

                event.preventDefault();

                alert("Please select a painting first.");

                return;
            }

            if (!validateFile(input.files[0])) {

                event.preventDefault();

                return;
            }

            if (button) {

                button.disabled = true;

                button.innerHTML = `
                    <span class="spinner-border spinner-border-sm me-2"></span>
                    Screening and Analyzing Painting...
                `;

            }

        });

    }


    // =============================================
    // SECTION 08: PROBABILITY CHART
    // =============================================

    const probabilities = window.paintingProbabilities;

    const canvas = document.getElementById(
        "probabilityChart"
    );
console.log("========== CHART DIAGNOSTICS ==========");

console.log("Chart.js available:", typeof window.Chart);

console.log("Probability data:", probabilities);

console.log("Canvas element:", canvas);

console.log(
    "Canvas parent dimensions:",
    canvas?.parentElement?.getBoundingClientRect()
);

console.log("=======================================");
console.log("Chart.js:", typeof Chart);
console.log("Probabilities:", probabilities);
console.log("Canvas:", canvas);
    if (
        probabilities &&
        canvas &&
        window.Chart
    ) {

        new Chart(canvas, {

            type: "bar",

            data: {

                labels: probabilities.map(
                    item => item.name
                ),

                datasets: [{

                    label: "Class probability (%)",

                    data: probabilities.map(
                        item => item.value
                    ),

                    backgroundColor: probabilities.map(item => {

                        const colors = {
                            "Desolate": "#006E4F",
                            "Elegant": "#3EB134",
                            "Majestic": "#8AAE91",
                            "Tranquil": "#547C69",
                            "Vibrant": "#A1B5A4"
                        };

                        return colors[item.name] || "#006E4F";

                    }),

                    borderRadius: 5,

                    barPercentage: 0.90,

                    categoryPercentage: 1.00,

                    maxBarThickness: 14
                }]

            },


            options: {

                indexAxis: "y",

                responsive: true,

                maintainAspectRatio: false,


                plugins: {

                    legend: {

                        display: false

                    },

                    tooltip: {

                        callbacks: {

                            label: function (context) {

                                return (
                                    " Probability: "
                                    + context.parsed.x.toFixed(2)
                                    + "%"
                                );

                            }

                        }

                    }

                },


                scales: {

                    x: {

                        beginAtZero: true,

                        max: 100,

                        title: {

                            display: true,

                            text: "Probability (%)"

                        },

                        ticks: {

                            callback: function (value) {

                                return value + "%";

                            }

                        }

                    },


                    y: {

                        grid: {

                            display: false

                        }

                    }

                }

            }

        });

    }

});
