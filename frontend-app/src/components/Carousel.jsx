import { useCallback, useEffect, useRef, useState } from 'react';
import Image from 'next/image';
import styles from '@/styles/Carousel.module.css';

const Carousel = ({
	data = [],
	autoscroll = true,
}) => {
	const sliderRef = useRef(null);
	const cardWidthRef = useRef(0);
	const [sliderWidth, setSliderWidth] = useState('1000px');
	const [currentElement, setCurrentElement] = useState(0);
	const currentElementRef = useRef(0);
	const AUTO_SCROLL_DELAY = 3000;
	const [isHovering, setIsHovering] = useState(false);

	// Syncs the ref with the state
	useEffect(() => {
		currentElementRef.current = currentElement;
	}, [currentElement]);

	// Get width of the slider and also handle resizing
	useEffect(() => {
		const slider = sliderRef.current;
		if (!slider || !slider.children.length) return;

		const firstCard = slider.children[0];

		const observer = new ResizeObserver((entries) => {
			const width = entries[0].contentRect.width;

			cardWidthRef.current = width;
			setSliderWidth(`${width}px`);

			// keep scroll position consistent after resize
			slider.scrollTo({
				left: width * currentElementRef.current,
				behavior: 'auto'
			});
		});

		observer.observe(firstCard);
		return () => observer.disconnect();
	}, [data]);

	// Handle arrow button presses
	const moveNext = useCallback(() => {
		setCurrentElement(prev =>
			prev + 1 > data.length - 1 ? 0 : prev + 1
		);
	}, [data.length]);

	const movePrev = useCallback(() => {
		setCurrentElement(prev =>
			prev <= 0 ? data.length - 1 : prev - 1
		);
	}, [data.length]);

	// Update the slider position on the screen
	// This effect runs whenever currentElement changes
	useEffect(() => {
		const slider = sliderRef.current;

		if (!slider) return;

		slider.scrollTo({
			left: cardWidthRef.current * currentElement,
			behavior: 'smooth'
		});
	}, [currentElement]);


	// Autoscroll
	useEffect(() => {
		if (!autoscroll || isHovering || data.length === 0) return;

		const id = setInterval(() => {
			moveNext();
		}, AUTO_SCROLL_DELAY);

		return () => clearInterval(id);
	}, [autoscroll, isHovering, data.length, moveNext, currentElement]);

	return (
		<div
			className={styles['container']}
			onMouseEnter={() => setIsHovering(true)}
			onMouseLeave={() => setIsHovering(false)}
		>
			<div className={styles['carousel-container']}>
                <Image
                    src="/assets/icons/left-arrow.svg"
                    alt="left arrow"
                    width={30}
                    height={30}
                    className={styles['arrow']}
                    onClick={movePrev}
                />
                <div
                    className={styles['slider']}
                    ref={sliderRef}
                    style={{
                        maxWidth: sliderWidth,
                        width: sliderWidth,
                    }}
                >
                    {data.map((dataObj, _idx) =>
                        <div className={styles['card-container']} key={dataObj.id}>
                            <Image
                                src={dataObj.src}
                                className={styles['card-image']}
                                draggable={false}
                            />
                        </div>
                    )}
                </div>
                <Image
                    src="/assets/icons/right-arrow.svg"
                    alt="right arrow"
                    width={30}
                    height={30}
                    className={styles['arrow']}
                    onClick={moveNext}
                />
            </div>
		</div>
	);
};

export default Carousel;
