import "./globals.css";

export const metadata = {
    title: "Stigmergic-XRAG",
    description: "Explainable startup outcome prediction"
};

export default function RootLayout({ children }) {
    return (
        <html lang="en">
            <body>{children}</body>
        </html>
    );
}
