import { useState, useEffect, useRef, useCallback } from "react";
import styles from "./Carousel.module.css";
import "@fortawesome/fontawesome-free/css/all.min.css";

export default function Carousel({ data, autoscroll = true }) {
	const [currentIndex, setCurrentIndex] = useState(0);
	const [isAnimating, setIsAnimating] = useState(false);
	const [isHovering, setIsHovering] = useState(false);

	const sliderRef = useRef(null);
	const cardWidthRef = useRef(0);

	const AUTO_SCROLL_DELAY = 3000;

	const getPrevIndex = useCallback(() => {
		return (currentIndex - 1 + data.length) % data.length;
	}, [currentIndex, data.length]);

	const getNextIndex = useCallback(() => {
		return (currentIndex + 1) % data.length;
	}, [currentIndex, data.length]);

	// detect card width
	useEffect(() => {
		const slider = sliderRef.current;

		if (!slider) return;

		const currentCard = slider.children[1];

		if (!currentCard) return;

		const observer = new ResizeObserver((entries) => {
			const width = entries[0].contentRect.width;

			cardWidthRef.current = width;

			// reset track position
			slider.style.transform = `translateX(-${width}px)`;
		});

		observer.observe(currentCard);

		return () => observer.disconnect();
	}, [data]);

	const moveNext = useCallback(() => {
		if (isAnimating) return;

		const slider = sliderRef.current;

		if (!slider) return;

		setIsAnimating(true);

		slider.style.transition = "transform 500ms ease";

		slider.style.transform = `translateX(-${
			cardWidthRef.current * 2
		}px)`;

		setTimeout(() => {
			slider.style.transition = "none";

			setCurrentIndex((prev) =>
				prev + 1 > data.length - 1 ? 0 : prev + 1
			);

			slider.style.transform = `translateX(-${cardWidthRef.current}px)`;

			requestAnimationFrame(() => {
				setIsAnimating(false);
			});
		}, 500);
	}, [data.length, isAnimating]);

	const movePrev = useCallback(() => {
		if (isAnimating) return;

		const slider = sliderRef.current;

		if (!slider) return;

		setIsAnimating(true);

		slider.style.transition = "transform 500ms ease";

		slider.style.transform = `translateX(0px)`;

		setTimeout(() => {
			slider.style.transition = "none";

			setCurrentIndex((prev) =>
				prev <= 0 ? data.length - 1 : prev - 1
			);

			slider.style.transform = `translateX(-${cardWidthRef.current}px)`;

			requestAnimationFrame(() => {
				setIsAnimating(false);
			});
		}, 500);
	}, [data.length, isAnimating]);

	useEffect(() => {
		if (!autoscroll || isHovering || data.length === 0) return;

		const id = setInterval(() => {
			moveNext();
		}, AUTO_SCROLL_DELAY);

		return () => clearInterval(id);
	}, [autoscroll, isHovering, moveNext, data.length]);

	const prevImage = data[getPrevIndex()];
	const currentImage = data[currentIndex];
	const nextImage = data[getNextIndex()];

	return (
		<div
			className={styles.container}
			onMouseEnter={() => setIsHovering(true)}
			onMouseLeave={() => setIsHovering(false)}
		>
			<i
				className={`fa-solid fa-chevron-left ${styles['carousel-arrow']} ${styles['left']}`}
				onClick={movePrev}
			/>

			<div className={styles.viewport}>
				<div
					ref={sliderRef}
					className={styles.track}
				>
					<img
						src={prevImage.src}
						className={styles.card}
						alt=""
						draggable={false}
					/>

					<img
						src={currentImage.src}
						className={styles.card}
						alt=""
						draggable={false}
					/>

					<img
						src={nextImage.src}
						className={styles.card}
						alt=""
						draggable={false}
					/>
				</div>
			</div>

			<i
				className={`fa-solid fa-chevron-right ${styles['carousel-arrow']} ${styles['right']}`}
				onClick={moveNext}
			/>
		</div>
	);
}
