package main

import (
	"fmt"
	"strconv"

	codeengine "github.com/glloydNAT/ninthNotch/code-engine"
	"github.com/glloydNAT/ninthNotch/fraction"
)

func main() {
	fmt.Println("Hello, welcome to Ninth Notch")

	textStr := "020008009019"
	fmt.Println(textStr)
	textStr = "0." + textStr
	fmt.Println(textStr)

	textFloat64, err := strconv.ParseFloat(textStr, 64)
	if err != nil {
		panic(err)
	}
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
	fmt.Println(attempt1)

	testStr2 := "ab"
	println(testStr2)

	numStr := codeengine.EncodeString(testStr2)
	numStrStr := numStr.String()
	fmt.Println(numStrStr)

	strNum := codeengine.DecodeRat(numStr)
	fmt.Println((strNum))

	if err != nil {
		panic(err)
	}
}
