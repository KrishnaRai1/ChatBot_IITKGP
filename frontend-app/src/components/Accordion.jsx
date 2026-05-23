import React, { useState } from 'react';
import './Accordion.css'; // We will create this file or you can import from App.css if preferred

function Accordion({ items }) {
    const [activeIndex, setActiveIndex] = useState(null);

    const onTitleClick = (index) => {
        setActiveIndex(index === activeIndex ? null : index);
    };

    return (
        <div className="accordion-container">
            {items.map((item, index) => {
                const active = index === activeIndex ? 'active' : '';

                return (
                    <div className="accordion-item" key={item.title}>
                        <div
                            className={`accordion-title ${active}`}
                            onClick={() => onTitleClick(index)}
                        >
                            <span className="accordion-title-text">{item.title}</span>
                            <span className="accordion-icon">{active ? '-' : '+'}</span>
                        </div>
                        <div className={`accordion-content ${active}`}>
                            <p>{item.content}</p>
                        </div>
                    </div>
                );
            })}
        </div>
    );
}

export default Accordion;
