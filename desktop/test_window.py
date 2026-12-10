
"""Test native macOS window using PyWebView."""

import webview


def main():
    window = webview.create_window(
        title="InkSense - Chinese Painting Aesthetic Classification",
        html="""
        <html>
        <head>
            <title>InkSense</title>
            <style>
                body {
                    font-family: -apple-system, sans-serif;
                    background: #f5f2eb;
                    text-align: center;
                    padding: 100px 20px;
                    color: #292720;
                }
                h1 {
                    font-size: 32px;
                }
                p {
                    font-size: 17px;
                }
            </style>
        </head>
        <body>
            <h1>InkSense</h1>
            <p>Chinese Painting Aesthetic Classification</p>
            <p>Native macOS desktop window initialized.</p>
        </body>
        </html>
        """,
        width=1100,
        height=750,
        resizable=True
    )

    webview.start(debug=False)


if __name__ == "__main__":
    main()
