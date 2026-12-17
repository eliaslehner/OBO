/*!
 * Adapted from shadcn/ui, registry/new-york-v4/ui/{button,dialog,slider,tabs}.
 * https://ui.shadcn.com/r/styles/new-york-v4/
 * Styles use data-slot selectors in the site stylesheet.
 *
 * MIT License
 * Copyright (c) 2023 shadcn
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
import { Slot } from "@radix-ui/react-slot";
import * as DialogPrimitive from "@radix-ui/react-dialog";
import * as SliderPrimitive from "@radix-ui/react-slider";
import * as TabsPrimitive from "@radix-ui/react-tabs";

export function Button({ variant = "default", size = "default", asChild, ...props }) {
  const Comp = asChild ? Slot : "button";
  return <Comp type={asChild ? undefined : "button"} data-slot="button"
    data-variant={variant} data-size={size} {...props} />;
}

export const Dialog = DialogPrimitive.Root;

export function DialogTrigger(props) {
  return <DialogPrimitive.Trigger data-slot="dialog-trigger" {...props} />;
}

export function DialogClose(props) {
  return <DialogPrimitive.Close data-slot="dialog-close" {...props} />;
}

export function DialogContent(props) {
  return (
    <DialogPrimitive.Portal>
      <DialogPrimitive.Overlay data-slot="dialog-overlay" />
      <DialogPrimitive.Content data-slot="dialog-content" {...props} />
    </DialogPrimitive.Portal>
  );
}

export function DialogTitle(props) {
  return <DialogPrimitive.Title data-slot="dialog-title" {...props} />;
}

export function DialogDescription(props) {
  return <DialogPrimitive.Description data-slot="dialog-description" {...props} />;
}

export function Slider({
  value, defaultValue, min = 0, max = 100,
  "aria-label": label, "aria-labelledby": labelledBy, "aria-valuetext": valueText,
  ...props
}) {
  const values = value ?? defaultValue ?? [min];
  return (
    <SliderPrimitive.Root data-slot="slider" value={value}
      defaultValue={defaultValue} min={min} max={max} {...props}>
      <SliderPrimitive.Track data-slot="slider-track">
        <SliderPrimitive.Range data-slot="slider-range" />
      </SliderPrimitive.Track>
      {values.map((_, index) => (
        <SliderPrimitive.Thumb key={index} data-slot="slider-thumb"
          aria-label={label} aria-labelledby={labelledBy} aria-valuetext={valueText} />
      ))}
    </SliderPrimitive.Root>
  );
}

export function Tabs({ orientation = "horizontal", ...props }) {
  return <TabsPrimitive.Root data-slot="tabs" orientation={orientation} {...props} />;
}

export function TabsList({ variant = "default", ...props }) {
  return <TabsPrimitive.List data-slot="tabs-list" data-variant={variant} {...props} />;
}

export function TabsTrigger(props) {
  return <TabsPrimitive.Trigger data-slot="tabs-trigger" {...props} />;
}

export function TabsContent(props) {
  return <TabsPrimitive.Content data-slot="tabs-content" {...props} />;
}
