import React from 'react';

function Documents() {
    const pdfFiles = [
        { name: "PDF.pdf", label: "General PDF Document" },
        { name: "dscrules.pdf", label: "DSC Rules" },
        { name: "mbmrules.pdf", label: "MBM Rules" },
        { name: "mmstrules.pdf", label: "MMST Rules" },
        { name: "msrules.pdf", label: "MS Rules" },
        { name: "mtech_mcp (1).pdf", label: "M.Tech MCP Rules (Alternate)" },
        { name: "mtech_mcp.pdf", label: "M.Tech MCP Rules" },
        { name: "pgdiploma.pdf", label: "PG Diploma Guidelines" },
        { name: "phdrules_revised.pdf", label: "PhD Rules (Revised)" },
        { name: "regulation_UG_corrected.pdf", label: "UG Regulations (Corrected)" }
    ];

    return (
        <main className="hero" style={{ flexDirection: 'column', alignItems: 'flex-start', justifyContent: 'flex-start', paddingTop: '4rem' }}>
            <div className="hero-content" style={{ maxWidth: '900px', width: '100%', margin: '0 auto' }}>
                <h2 style={{ marginBottom: '1rem' }}>Academic Documents</h2>
                <p style={{ color: 'var(--text-secondary)', marginBottom: '2rem', fontSize: '1.2rem' }}>
                    Download rule books, regulations, and other essential academic documents.
                </p>
                <div style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))',
                    gap: '1rem'
                }}>
                    {pdfFiles.map((pdf, index) => (
                        <a
                            key={index}
                            href={`/data/${pdf.name}`}
                            target="_blank"
                            rel="noopener noreferrer"
                            style={{
                                display: 'flex',
                                alignItems: 'center',
                                padding: '1rem',
                                border: '1px solid var(--border-color)',
                                borderRadius: '8px',
                                textDecoration: 'none',
                                color: 'var(--text-primary)',
                                backgroundColor: 'var(--card-bg)',
                                transition: 'background-color 0.3s'
                            }}
                            onMouseOver={(e) => e.currentTarget.style.backgroundColor = 'var(--hover-color)'}
                            onMouseOut={(e) => e.currentTarget.style.backgroundColor = 'var(--card-bg)'}
                        >
                            <span style={{ fontSize: '1.5rem', marginRight: '1rem' }}>📄</span>
                            <span style={{ fontWeight: '500' }}>{pdf.label}</span>
                        </a>
                    ))}
                </div>
            </div>
        </main>
    );
}

export default Documents;
