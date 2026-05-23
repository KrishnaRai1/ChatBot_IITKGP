import React from 'react';
import Accordion from '../components/Accordion';

function AcademicUnits() {
    const units = [
        {
            title: "Faculty of Engineering and Architecture (FoE&A)",
            content: "Comprises departments working on cutting-edge functional and structural engineering, bringing together architecture, civil, mechanical, and core technological advancements."
        },
        {
            title: "Faculty of Sciences (FoS)",
            content: "Fosters fundamental research and robust scientific education across physics, chemistry, mathematics, and earth sciences."
        },
        {
            title: "Faculty of Biosciences & Biotechnology",
            content: "Focuses on advanced life sciences, genetics, molecular biology, and innovative biotechnological interventions."
        },
        {
            title: "Faculty of Interdisciplinary Studies",
            content: "Promotes collaborative research and courses across multiple traditional domains, fostering innovation at intersectional boundaries."
        },
        {
            title: "Rajiv Gandhi School of Intellectual Property Law",
            content: "Pioneering institute offering specialized education in intellectual property law with a strong technological interface."
        },
        {
            title: "Vinod Gupta School of Management",
            content: "Premier management school at IIT Kharagpur developing dynamic business leaders with a strong technical foundation."
        },
        {
            title: "Dean, Research and Development (R&D)",
            content: "Oversees and facilitates sponsored research, industrial consultancy, and large-scale academic projects across the institute."
        },
        {
            title: "Dr B C Roy Multi Speciality Medical Research Centre",
            content: "A state-of-the-art medical research facility integrating advanced healthcare delivery with translational medical research."
        }
    ];

    return (
        <main className="hero" style={{ flexDirection: 'column', alignItems: 'flex-start', justifyContent: 'flex-start', paddingTop: '4rem' }}>
            <div className="hero-content" style={{ maxWidth: '900px', width: '100%', margin: '0 auto' }}>
                <h2 style={{ marginBottom: '1rem' }}>Academic Units</h2>
                <p style={{ color: 'var(--text-secondary)', marginBottom: '2rem', fontSize: '1.2rem' }}>
                    Explore the diverse faculties, schools, and research centers that constitute the academic framework of IIT Kharagpur.
                </p>
                <Accordion items={units} />
            </div>
        </main>
    );
}

export default AcademicUnits;
