import React from 'react';

function About() {
    return (
        <main className="hero" style={{ flexDirection: 'column', alignItems: 'center', justifyContent: 'flex-start', padding: '5rem 2rem' }}>
            <div className="hero-content" style={{ maxWidth: '900px', width: '100%', margin: '0 auto' }}>

                <div style={{ marginBottom: '4rem', textAlign: 'center' }}>
                    <h2 style={{
                        fontSize: '2.5rem',
                        fontWeight: '600',
                        letterSpacing: '-0.02em',
                        marginBottom: '1.5rem',
                        color: 'var(--text-primary)'
                    }}>
                        Indian Institute of Technology Kharagpur
                    </h2>
                    <p style={{
                        color: 'var(--text-secondary)',
                        fontSize: '1.15rem',
                        lineHeight: '1.8',
                        fontWeight: '400',
                        maxWidth: '800px',
                        margin: '0 auto'
                    }}>
                        Established in 1951, IIT Kharagpur is the first and largest of the Indian Institutes of Technology. Recognized as an Institute of National Importance, it stands as a pillar of global excellence in science, engineering, and management.
                    </p>
                </div>

                <div style={{
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '2.5rem'
                }}>
                    {/* Vision Section */}
                    <div style={{
                        padding: '2.5rem',
                        borderTop: '4px solid var(--text-primary)',
                        backgroundColor: 'var(--card-bg)',
                        boxShadow: '0 2px 10px rgba(0,0,0,0.03)',
                        borderRadius: '0 0 8px 8px'
                    }}>
                        <h3 style={{ marginBottom: '1rem', color: 'var(--text-primary)', fontSize: '1.25rem', fontWeight: '600', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Vision</h3>
                        <p style={{ color: 'var(--text-secondary)', lineHeight: '1.7', margin: 0, fontSize: '1.1rem' }}>
                            To be a centre of excellence in education and research, producing global leaders in science, technology and management.
                        </p>
                    </div>

                    {/* Mission Section */}
                    <div style={{
                        padding: '2.5rem',
                        borderTop: '4px solid var(--text-primary)',
                        backgroundColor: 'var(--card-bg)',
                        boxShadow: '0 2px 10px rgba(0,0,0,0.03)',
                        borderRadius: '0 0 8px 8px'
                    }}>
                        <h3 style={{ marginBottom: '1rem', color: 'var(--text-primary)', fontSize: '1.25rem', fontWeight: '600', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Mission</h3>
                        <p style={{ color: 'var(--text-secondary)', lineHeight: '1.7', margin: 0, fontSize: '1.1rem' }}>
                            To impart highest quality education to students to build their capacity and enhancing their skills so as to make them globally competitive.
                        </p>
                    </div>

                    {/* Motto Section */}
                    <div style={{
                        padding: '2.5rem',
                        borderTop: '4px solid var(--text-primary)',
                        backgroundColor: 'var(--card-bg)',
                        boxShadow: '0 2px 10px rgba(0,0,0,0.03)',
                        borderRadius: '0 0 8px 8px'
                    }}>
                        <h3 style={{ marginBottom: '1rem', color: 'var(--text-primary)', fontSize: '1.25rem', fontWeight: '600', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Motto</h3>
                        <div style={{ color: 'var(--text-secondary)', lineHeight: '1.7', fontSize: '1.1rem' }}>
                            <span style={{ fontWeight: '600', color: 'var(--text-primary)' }}>"योगः कर्मसु कौशलम्"</span> (Yoga Karmasu Kaushalam)
                            <br />
                            <span style={{ fontStyle: 'italic', marginTop: '0.5rem', display: 'inline-block' }}>
                                Excellence in action is Yoga
                            </span>
                        </div>
                    </div>
                </div>

            </div>
        </main>
    );
}

export default About;
