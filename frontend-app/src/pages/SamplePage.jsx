import React from 'react';

function SamplePage({ title }) {
    return (
        <main className="hero" style={{ flexDirection: 'column', alignItems: 'flex-start', justifyContent: 'center' }}>
            <div className="hero-quote" style={{ maxWidth: '800px' }}>
                <span className="quote-marks">“</span>
                <h2>{title} Content</h2>
                <p style={{ marginTop: '1rem', color: 'var(--text-secondary)', fontWeight: 'normal', fontSize: '1.1rem' }}>
                    This is a generated sample page for the {title} section. The layout perfectly integrates with our custom React Vite framework and standard theme styling.
                </p>
            </div>
        </main>
    );
}

export default SamplePage;
