import React from 'react';
import Accordion from '../components/Accordion';

function Programs() {
    const programsData = [
        {
            title: "Programs",
            content: "A wide variety of academic programs tailored to foster academic excellence, spanning undergraduate, postgraduate, and doctoral degrees."
        },
        {
            title: "UG Curricula",
            content: "Detailed curricula for our B.Tech and B.Arch programs, designed to build a strong foundation in core engineering, science, and humanities."
        },
        {
            title: "PG Curricula",
            content: "Comprehensive M.Tech, M.Sc, and MBA curricula focused on specialized research, professional skills, and advanced academic learning."
        },
        {
            title: "Certificate of Excellence in Research",
            content: "An acknowledgment of outstanding research contributions by students, encouraging high-impact publications and technological innovations."
        }
    ];

    return (
        <main className="hero" style={{ flexDirection: 'column', alignItems: 'flex-start', justifyContent: 'flex-start', paddingTop: '4rem' }}>
            <div className="hero-content" style={{ maxWidth: '900px', width: '100%', margin: '0 auto' }}>
                <h2 style={{ marginBottom: '1rem' }}>Academic Programs</h2>
                <p style={{ color: 'var(--text-secondary)', marginBottom: '2rem', fontSize: '1.2rem' }}>
                    Discover the academic pathways and curricula designed to impart profound knowledge and technical expertise.
                </p>
                <Accordion items={programsData} />
            </div>
        </main>
    );
}

export default Programs;
