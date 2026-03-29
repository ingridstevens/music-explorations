\version "2.24.0"

\score {
  \new Staff {
    \clef treble
    \key c \major
    \time 4/4

    f'4 d'4 d'4 f'4
    f'4 d'4 d'4 a'4
    d'4 d'4
  }

  \layout { }
  \midi {
    \tempo 4 = 80
  }
}