# Ninth Notch Compression

## Rename
Rename: "Ninth Notch Compression" (NNC)

## Thoughts
Convert all letters/punctuation to symbol of type 0001, 0010.  concatenate in string.  Index all groupings of 0 (by size: 0, 00, 000), replacing each as they're indexed with another symbol (i.e., @). Index occurrences of @, removing them from the string as they're found.  Reduce the string to a series of 1s (11111111...). Store length of string of 1s and the decode índices as (string?).

## Notes
I've imported a go-fraction package provided by Nethruster (i've copied their fraction library into this package directly).  It uses int64 internally, so it doesn't provide high-enough precision for out-of-the-box usage here.  It will need to be refactored to use the math.big int/rat types. A cursory examination of the go-fraction package code indicates this should be fairly straightforward. 

I'm currently putting together a "decoder ring" to encode/decode text...



## The Idea

https://fb.watch/nzYP8dhE9R/

While using a metal rod (or other material basis) is an interesting concept, practically speaking, it may be difficult to mark the rod precisely enough to allow accurate decoding.  

That said... it would be far easier to develop a computer program to convert a digitized text into a rational decimal along the lines described in this video and then to determine the fractional form.  A simple flat file of comma separated values could then be populated with such fractions, allowing an entire library to be stored in a vastly compressed form.  

There may be issues relating to the length of the decimal string depending on the programming language used.  For instance, in C++, the maximum decimal length (after the zero) is 2^28 or 268,435,456.  In golang (using a third-party package), it's 2^32 or 2,147,483,648.  That means that a decimal in C++ could contain 89,478,485 characters (individual letters or spaces), while a golang implementation could contain 715,827,882. That means, a C++ implementation should be able to contain somewhere between 12,000 and 21,000 words per decimal.  A golang implementation should be able to contain between 1 and 1.7 billion words.  Marcel Proust's "In Search of Lost Time" clocks in at 1.5 million words.  Therefore, a golang implementation would be sufficient to contain that book easily but a c++ implementation would not.

For the sake of convenience, a relational database could be used to store the various texts' titles and/or other relevant metadata along with the fractional encoding of the text.  

A front-end search and display system could be built allowing one to search for and decode texts on the fly, perhaps outputting as a pdf for viewing purposes.  This implies, however, that formatting information is also stored, which complicates the process to some extent.  Parallel decoding processes could reduce the time-cost of on the fly decoding.  Assuming that the beginning of the text will always be required first would further allow a kind of pseudo Just-In-Time decoding (the parallel decoding processes would begin after the beginning of the text is being decoded and would "fill in" the display body upon individual process completion in a manner akin to javascript DOM manipulation).  Such mechanisms may require a non-pdf display basis (in fact HTML may be preferred).

Such a system, assuming it was fast enough for convenient use (seemingly as fast as the full file download of the same text), could easily store hundreds of thousands of texts in a relatively small database file, allowing for easy transfer and backup.