package ninthnotch

import (
	"fmt"
	"math/big"
	"strconv"
	"strings"
)

func AsStringFromFloat(precision int, amount *big.Float) (string, error) {
	fmtString := fmt.Sprintf("%%.%df", precision)
	return fmt.Sprintf(strings.TrimRight(strings.TrimRight(fmt.Sprintf(fmtString, amount), "0"), ".")), nil
}

func EncodeString(inputString string) big.Rat {
	encodedStr := "."
	for i := 0; i < len(inputString); i++ {
		char := string(inputString[i])
		switch char {
		case "a":
			encodedStr += "001"
		case "b":
			encodedStr += "002"
		}

	}

	encRat := new(big.Rat)
	encRat, ok := encRat.SetString(encodedStr)
	if !ok {
		fmt.Println("SetString:error")
	}
	return *encRat
}

func DecodeRat(inputRat big.Rat) string {

	numer := inputRat.Num()
	denom := inputRat.Denom()
	numerS := numer.String()
	denomS := denom.String()

	numerI64, err := strconv.ParseFloat(numerS, 64)
	denomI64, err := strconv.ParseFloat(denomS, 64)

	test := numerI64 / denomI64
	testS := fmt.Sprintf("%f", test)

	fmt.Println(test)
	fmt.Println(testS)

	prefix := "0."
	testS = strings.TrimPrefix(testS, prefix)
	fmt.Println(testS)

	// testS is now the encoded string.
	//must now be split every three characters and switch/cased
	//converted to letters/symbols

	/* ratDec := new(string)

	println(ratDec)
	decStr, err := AsStringFromFloat(10000, ratDec) */
	if err != nil {
		fmt.Println("SetString:error")
	}

	ret := ""
	return ret
}
