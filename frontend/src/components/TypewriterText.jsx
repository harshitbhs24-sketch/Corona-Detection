
import React from 'react';
import { motion } from 'framer-motion';
import { cn } from '../utils';

const TypewriterText = ({ text, className }) => {
    return (
        <motion.div
            className={cn("overflow-hidden whitespace-nowrap border-r-4 border-scientific-500 pr-2", className)}
            initial={{ width: 0 }}
            animate={{ width: "100%" }}
            transition={{ duration: 2, ease: "easeInOut", steps: 40 }}
        >
            {text}
        </motion.div>
    );
};

export default TypewriterText;
