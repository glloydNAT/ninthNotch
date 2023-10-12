package main

import (
	"fmt"

	ninthnotch "github.com/glloydNAT/ninthNotch/code-engine/decoderRing"
)

func main() {
	fmt.Println("Hello, welcome to Ninth Notch")

	/* textStr := "020008009019"
	fmt.Println(textStr)
	textStr = "0." + textStr
	fmt.Println(textStr)

	textFloat64, err := strconv.ParseFloat(textStr, 64)
	//strconv.Atoi(textStr)
	//textFloat64 := float64(textInt)
	textFrac, err := fraction.FromFloat64(textFloat64)

	fmt.Println(textFrac)
	numer := textFrac.Numerator()
	denom := textFrac.Denominator()
	numerF := float64(numer)
	denomF := float64(denom)
	println(numerF)
	println(denomF)
	attempt1 := numerF / denomF
	fmt.Println(attempt1) */

	testStr2 := "ab"
	println(testStr2)

	numStr := ninthnotch.EncodeString(testStr2)
	numStrStr := numStr.String()
	fmt.Println(numStrStr)

	strNum := ninthnotch.DecodeRat(numStr)
	fmt.Println((strNum))

	/*if err != nil {
		panic(err)
	}*/
}
