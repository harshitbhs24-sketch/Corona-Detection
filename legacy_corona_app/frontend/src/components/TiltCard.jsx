
import React, { useRef } from 'react';
import { motion } from 'framer-motion';
import { cn } from '../utils';

const TiltCard = ({ children, className, onClick, isSelected }) => {
    const x = useRef(0);
    const y = useRef(0);
    const ref = useRef(null);

    const handleMouseMove = (e) => {
        if (!ref.current) return;
        const rect = ref.current.getBoundingClientRect();
        const width = rect.width;
        const height = rect.height;
        const mouseX = e.clientX - rect.left;
        const mouseY = e.clientY - rect.top;
        const xPct = mouseX / width - 0.5;
        const yPct = mouseY / height - 0.5;
        x.current = xPct;
        y.current = yPct;
        ref.current.style.transform = `rotateY(${xPct * 10}deg) rotateX(${yPct * -10}deg) scale(1.02)`;
    };

    const handleMouseLeave = () => {
        if (!ref.current) return;
        x.current = 0;
        y.current = 0;
        ref.current.style.transform = `rotateY(0deg) rotateX(0deg) scale(1)`;
    };

    return (
        <motion.div
            ref={ref}
            onMouseMove={handleMouseMove}
            onMouseLeave={handleMouseLeave}
            onClick={onClick}
            className={cn(className, "transition-transform duration-200 ease-out transform-gpu perspective-1000")}
            style={{ transformStyle: 'preserve-3d' }}
        >
            {children}
        </motion.div>
    );
};

export default TiltCard;
